"""
preprocessing/feature_pipeline.py — Fixed & Real-Data Aligned
==============================================================
BUG FIXES from v1:
  ✓ FEATURE_DIM is now DERIVED from actual output, not hardcoded
  ✓ feature_vector_to_array returns fixed-size array verified at runtime
  ✓ FFT_TOP_K change propagates automatically everywhere

REAL DATA ALIGNMENT:
  3W dataset sensors map to feature groups:
  Pressure group : P-PDG, P-TPT, P-MON-CKP, P-JUS-CKGL (seal/hydrate detection)
  Temperature group: T-TPT, T-JUS-CKP, T-JUS-CKGL (thermal runaway, bearing wear)
  Flow group: QGL (pump efficiency, cavitation)
  Derived: delta-P (P-PDG − P-MON-CKP) — most sensitive to seal integrity
"""

from __future__ import annotations
from collections import deque, Counter
from dataclasses import dataclass, field, fields
from typing import Optional
import numpy as np


WINDOW_SIZE  = 128      # samples — reduced from 256 for faster response
STEP_SIZE    = 32       # 75% overlap
SAMPLE_RATE  = 50       # Hz (matches 3W dataset's 1Hz with upsampling, or real 50Hz daq)
FFT_TOP_K    = 6        # top FFT bins to keep


@dataclass
class FeatureVector:
    """
    Fixed-schema feature vector. Adding a field here automatically updates
    FEATURE_DIM — no manual sync needed (BUG FIX from v1).

    Organized by failure mode:
    ── Pressure (seal leak, cavitation, hydrate) ──────────────────────────────
    ── Temperature (bearing wear, thermal fault) ───────────────────────────────
    ── Flow (pump efficiency, cavitation) ─────────────────────────────────────
    ── Vibration FFT (bearing harmonics) ──────────────────────────────────────
    ── Cross-sensor (correlated fault signatures) ─────────────────────────────
    """
    window_end_ts: float = 0.0

    # ── Pressure group ────────────────────────────────────────────────────────
    p_pdg_mean:   float = 0.0   # downhole / discharge pressure mean
    p_pdg_std:    float = 0.0   # pressure variance (cavitation marker)
    p_pdg_min:    float = 0.0   # absolute minimum (seal breach detection)
    p_tpt_mean:   float = 0.0   # TPT pressure
    p_mon_mean:   float = 0.0   # upstream choke pressure
    delta_p_mean: float = 0.0   # P-PDG − P-MON (differential = seal health)
    delta_p_std:  float = 0.0   # differential variance

    # ── Temperature group ─────────────────────────────────────────────────────
    t_tpt_mean:   float = 0.0   # process temperature
    t_tpt_std:    float = 0.0
    t_tpt_delta:  float = 0.0   # temperature drift within window
    t_jus_mean:   float = 0.0   # downstream temperature (bearing proxy)
    t_jus_std:    float = 0.0
    t_jus_delta:  float = 0.0

    # ── Flow group ────────────────────────────────────────────────────────────
    flow_mean:    float = 0.0
    flow_std:     float = 0.0
    flow_min:     float = 0.0   # catches pump starve / cavitation onset

    # ── Statistical shape (vibration / any high-freq sensor) ─────────────────
    vib_rms:      float = 0.0
    vib_kurtosis: float = 0.0   # kurtosis > 3 = impulsive bearing fault

    # ── FFT bins (frequency-domain: bearing harmonics) ────────────────────────
    # These are LISTS — handled specially in to_array()
    fft_freqs:    list = field(default_factory=lambda: [0.0] * FFT_TOP_K)
    fft_mags:     list = field(default_factory=lambda: [0.0] * FFT_TOP_K)

    # ── Cross-sensor correlation ──────────────────────────────────────────────
    p_t_corr:     float = 0.0   # pressure–temp correlation (hydrate signature)
    p_flow_corr:  float = 0.0   # pressure–flow correlation (cavitation)

    # ── Metadata (not used as model input) ───────────────────────────────────
    label:        Optional[str] = None


# ── Compute FEATURE_DIM from the actual dataclass ────────────────────────────
# This is the FIX: FEATURE_DIM is derived, not hardcoded

def _compute_feature_dim() -> int:
    """Count scalar features + FFT list lengths."""
    scalar_count = 0
    list_count   = 0
    for f in fields(FeatureVector):
        if f.name in ("window_end_ts", "label"):
            continue
        if f.name in ("fft_freqs", "fft_mags"):
            list_count += FFT_TOP_K
        else:
            scalar_count += 1
    return scalar_count + list_count

FEATURE_DIM = _compute_feature_dim()


def feature_vector_to_array(fv: FeatureVector) -> np.ndarray:
    """
    Convert FeatureVector to a fixed-length float32 numpy array.
    Length is always FEATURE_DIM — verified at runtime.
    """
    scalars = []
    for f in fields(fv):
        if f.name in ("window_end_ts", "label", "fft_freqs", "fft_mags"):
            continue
        scalars.append(float(getattr(fv, f.name)))

    arr = np.array(scalars + list(fv.fft_freqs) + list(fv.fft_mags), dtype=np.float32)

    assert len(arr) == FEATURE_DIM, (
        f"Feature dimension mismatch: got {len(arr)}, expected {FEATURE_DIM}. "
        f"Update FFT_TOP_K consistently."
    )
    return arr


# ══════════════════════════════════════════════════════════════════════════════
#  Sliding Window Buffer
# ══════════════════════════════════════════════════════════════════════════════

class SlidingWindowBuffer:
    """
    Multi-channel ring buffer. Accepts frames from 3W sensor schema or
    any dict with overlapping keys.

    Flexible sensor intake: uses whichever of the mapped columns are present.
    """

    # Map from incoming JSON/dict keys → internal buffer name
    KEY_MAP = {
        # 3W column names
        "P-PDG":      "p_pdg",
        "P-TPT":      "p_tpt",
        "T-TPT":      "t_tpt",
        "P-MON-CKP":  "p_mon",
        "T-JUS-CKP":  "t_jus",
        "QGL":        "flow",
        # Mud pump / simulator names
        "pressure_psi":    "p_pdg",
        "tpt_pressure":    "p_tpt",
        "temp_c":          "t_tpt",
        "suction_psi":     "p_mon",
        "bearing_temp_c":  "t_jus",
        "flow_rate":       "flow",
        # Vibration (optional, for FFT)
        "vibration_g":     "vibration",
        "vib":             "vibration",
    }

    def __init__(self, window: int = WINDOW_SIZE, step: int = STEP_SIZE, rate: int = SAMPLE_RATE):
        self.window = window
        self.step   = step
        self.rate   = rate

        self._bufs  = {ch: deque(maxlen=window) for ch in
                       ["p_pdg","p_tpt","t_tpt","p_mon","t_jus","flow","vibration","ts","labels"]}
        self._since_emit = 0

    def push(self, frame: dict) -> Optional[FeatureVector]:
        # Map incoming keys
        mapped = {}
        for raw_key, val in frame.items():
            internal = self.KEY_MAP.get(raw_key)
            if internal and val is not None:
                try:
                    mapped[internal] = float(val)
                except (ValueError, TypeError):
                    pass

        if not mapped:
            return None

        for ch, val in mapped.items():
            if ch in self._bufs:
                self._bufs[ch].append(val)

        self._bufs["ts"].append(frame.get("timestamp", 0.0))
        self._bufs["labels"].append(frame.get("fault_label", "unknown"))
        self._since_emit += 1

        # Use p_pdg as fill-length reference
        ref_len = len(self._bufs["p_pdg"])
        if ref_len == self.window and self._since_emit >= self.step:
            self._since_emit = 0
            return self._extract()
        return None

    def _extract(self) -> FeatureVector:
        def arr(ch): return np.array(self._bufs[ch], dtype=np.float32)

        p_pdg = arr("p_pdg") if len(self._bufs["p_pdg"]) == self.window else np.zeros(self.window, dtype=np.float32)
        p_tpt = arr("p_tpt") if len(self._bufs["p_tpt"]) == self.window else p_pdg * 0.88
        t_tpt = arr("t_tpt") if len(self._bufs["t_tpt"]) == self.window else np.full(self.window, 68.0, dtype=np.float32)
        p_mon = arr("p_mon") if len(self._bufs["p_mon"]) == self.window else p_pdg * 0.30
        t_jus = arr("t_jus") if len(self._bufs["t_jus"]) == self.window else np.full(self.window, 42.0, dtype=np.float32)
        flow  = arr("flow")  if len(self._bufs["flow"])  == self.window else np.full(self.window, 0.0018, dtype=np.float32)
        vib   = arr("vibration") if len(self._bufs["vibration"]) == self.window else p_pdg / np.max(np.abs(p_pdg) + 1e-9)

        delta_p = p_pdg - p_mon

        fft_freqs, fft_mags = self._fft_topk(vib)

        label = Counter(self._bufs["labels"]).most_common(1)[0][0]

        return FeatureVector(
            window_end_ts = float(self._bufs["ts"][-1]) if self._bufs["ts"] else 0.0,

            p_pdg_mean    = float(np.mean(p_pdg)),
            p_pdg_std     = float(np.std(p_pdg)),
            p_pdg_min     = float(np.min(p_pdg)),
            p_tpt_mean    = float(np.mean(p_tpt)),
            p_mon_mean    = float(np.mean(p_mon)),
            delta_p_mean  = float(np.mean(delta_p)),
            delta_p_std   = float(np.std(delta_p)),

            t_tpt_mean    = float(np.mean(t_tpt)),
            t_tpt_std     = float(np.std(t_tpt)),
            t_tpt_delta   = float(t_tpt[-1] - t_tpt[0]),
            t_jus_mean    = float(np.mean(t_jus)),
            t_jus_std     = float(np.std(t_jus)),
            t_jus_delta   = float(t_jus[-1] - t_jus[0]),

            flow_mean     = float(np.mean(flow)),
            flow_std      = float(np.std(flow)),
            flow_min      = float(np.min(flow)),

            vib_rms       = float(np.sqrt(np.mean(vib**2))),
            vib_kurtosis  = float(self._kurtosis(vib)),

            fft_freqs     = fft_freqs.tolist(),
            fft_mags      = fft_mags.tolist(),

            p_t_corr      = float(self._safe_corr(p_pdg, t_tpt)),
            p_flow_corr   = float(self._safe_corr(p_pdg, flow)),

            label         = label,
        )

    def _fft_topk(self, signal: np.ndarray):
        windowed = signal * np.hanning(len(signal))
        spectrum = np.abs(np.fft.rfft(windowed))
        freqs    = np.fft.rfftfreq(len(signal), d=1.0 / self.rate)
        idx      = np.argsort(spectrum)[-FFT_TOP_K:][::-1]
        return freqs[idx].astype(np.float32), spectrum[idx].astype(np.float32)

    @staticmethod
    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
        """
        Pearson correlation with two-layer guard against constant signals.

        Layer 1: Check std > 1e-4 (float32 constant arrays have std ~7.6e-6
                 due to IEEE-754 rounding — 1e-9 threshold was too tight).
        Layer 2: np.errstate(invalid='ignore') suppresses the divide warning
                 inside corrcoef as safety net, then we check for NaN.
        Returns 0.0 (uncorrelated) for any constant or near-constant signal.
        """
        if np.std(a) < 1e-4 or np.std(b) < 1e-4:
            return 0.0
        with np.errstate(invalid="ignore"):
            r = np.corrcoef(a, b)[0, 1]
        return 0.0 if (np.isnan(r) or np.isinf(r)) else float(r)

    @staticmethod
    def _kurtosis(x: np.ndarray) -> float:
        mu  = np.mean(x)
        std = np.std(x)
        if std < 1e-9:
            return 0.0
        return float(np.mean(((x - mu) / std) ** 4) - 3.0)

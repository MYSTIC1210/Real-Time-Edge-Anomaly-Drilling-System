"""
simulator/sensor_simulator.py — Real Data Replay (Fixed)
=========================================================
v2 CHANGES:
  ✓ PRIMARY MODE: Replays actual Petrobras 3W dataset CSVs over MQTT
    → Real sensor correlations, real noise characteristics, real fault signatures
  ✓ FALLBACK: Calibrated synthetic if no real data found (same as data_loader)
  ✓ Fixed: MQTT host passed via --host arg AND MQTT_HOST env var
  ✓ Fixed: Replay speed configurable (default 10× real-time for demo)
  ✓ Publishes in exact same JSON schema as inference engine expects
"""

import time
import json
import argparse
import logging
import os
import sys
import glob
import random
from pathlib import Path

import numpy as np
import paho.mqtt.client as mqtt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data.data_loader import (
    DATASET_3W, KAGGLE_CSV, FAULT_MAP_3W, STATS_3W
)

log = logging.getLogger("simulator")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

MQTT_HOST  = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT  = int(os.getenv("MQTT_PORT", 1883))
TOPIC_RAW  = "mudpump/sensors/raw"


# ── Sensor name normalization ─────────────────────────────────────────────────
NORMALIZE_MAP = {
    "P-PDG":      "pressure_psi",
    "P-TPT":      "tpt_pressure",
    "T-TPT":      "temp_c",
    "P-MON-CKP":  "suction_psi",
    "T-JUS-CKP":  "bearing_temp_c",
    "P-JUS-CKGL": "gl_pressure",
    "T-JUS-CKGL": "gl_temp",
    "QGL":        "flow_rate",
}


def normalize_frame(row: dict, fault_label: str, ts: float) -> dict:
    """Convert 3W column names to mud pump schema for MQTT publishing."""
    frame = {"timestamp": ts, "fault_label": fault_label}
    for src, dst in NORMALIZE_MAP.items():
        if src in row and row[src] is not None:
            try:
                frame[dst] = float(row[src])
            except (ValueError, TypeError):
                pass
    # Add synthetic vibration derived from pressure variance (proxy)
    if "pressure_psi" in frame and "tpt_pressure" in frame:
        dp = abs(frame["pressure_psi"] - frame["tpt_pressure"])
        frame["vibration_g"] = round(0.0002 * dp + random.gauss(0.8, 0.05), 4)
    return frame


# ══════════════════════════════════════════════════════════════════════════════
#  Replay Mode (Primary) — streams real 3W CSV files
# ══════════════════════════════════════════════════════════════════════════════

class ThreeWReplayer:
    """
    Streams Petrobras 3W CSV instances over MQTT.
    Cycles through all available instances, maintaining temporal order.
    """

    def __init__(self, client: mqtt.Client, speed: float = 10.0):
        self.client = client
        self.speed  = speed  # 10× = 10x faster than real-time
        self.files  = self._find_files()
        log.info(f"3W Replayer: found {len(self.files)} instance files (speed={speed}×)")

    def _find_files(self) -> list:
        patterns = [
            str(DATASET_3W / "dataset" / "*" / "*.csv"),
            str(DATASET_3W / "**" / "*.csv"),
        ]
        for p in patterns:
            files = glob.glob(p, recursive=True)
            if files:
                return sorted(files)
        return []

    def run(self):
        if not self.files:
            raise RuntimeError("No 3W CSV files found. Run: git clone https://github.com/petrobras/3W data/3W")

        import pandas as pd
        ts_wall = time.time()

        while True:
            random.shuffle(self.files)
            for fp in self.files:
                try:
                    df = pd.read_csv(fp)
                    df.columns = [c.strip() for c in df.columns]

                    if "class" not in df.columns:
                        continue

                    log.info(f"Replaying: {Path(fp).name} ({len(df)} rows)")

                    for _, row in df.iterrows():
                        fault_code  = int(row.get("class", 0)) if not np.isnan(row.get("class", 0)) else 0
                        fault_label = FAULT_MAP_3W.get(fault_code, "normal")
                        frame       = normalize_frame(row.to_dict(), fault_label, ts_wall)

                        payload = json.dumps(frame)
                        self.client.publish(TOPIC_RAW, payload, qos=0)

                        ts_wall += 1.0 / 50  # advance wall clock at 50 Hz
                        time.sleep(1.0 / (50 * self.speed))

                except Exception as e:
                    log.debug(f"Skipping {fp}: {e}")


# ══════════════════════════════════════════════════════════════════════════════
#  Kaggle Replay Mode (Secondary)
# ══════════════════════════════════════════════════════════════════════════════

class KaggleReplayer:
    def __init__(self, client: mqtt.Client, speed: float = 10.0):
        self.client = client
        self.speed  = speed

    def run(self):
        import pandas as pd
        df   = pd.read_csv(KAGGLE_CSV)
        df.columns = [c.strip() for c in df.columns]
        sensor_cols = [c for c in df.columns if c.startswith("sensor_")]

        # Map top sensors to our schema
        rename = {}
        if len(sensor_cols) >= 47:
            rename = {
                sensor_cols[0]:  "pressure_psi",
                sensor_cols[6]:  "temp_c",
                sensor_cols[11]: "suction_psi",
                sensor_cols[34]: "bearing_temp_c",
                sensor_cols[46]: "flow_rate",
            }

        status_map = {"NORMAL": "normal", "BROKEN": "bearing_wear", "RECOVERING": "recovering"}
        ts = time.time()

        log.info(f"Kaggle Replayer: {len(df):,} rows")
        while True:
            for _, row in df.iterrows():
                frame = {"timestamp": ts, "fault_label": status_map.get(str(row.get("machine_status","NORMAL")), "normal")}
                for src, dst in rename.items():
                    try:
                        frame[dst] = float(row[src])
                    except (ValueError, TypeError, KeyError):
                        pass
                if "pressure_psi" in frame:
                    frame["vibration_g"] = round(frame["pressure_psi"] * 0.0002 + random.gauss(0.8, 0.05), 4)

                self.client.publish(TOPIC_RAW, json.dumps(frame), qos=0)
                ts += 0.02
                time.sleep(0.02 / self.speed)


# ══════════════════════════════════════════════════════════════════════════════
#  Calibrated Fallback (no real data)
# ══════════════════════════════════════════════════════════════════════════════

class CalibratedFallback:
    """
    Uses 3W published statistics (not random) to generate realistic frames.
    Fault injection follows 3W temporal patterns (gradual onset, not step).
    """

    FAULT_CYCLE_S   = 90    # inject fault every 90s
    FAULT_DURATION_S= 25    # fault lasts 25s

    def __init__(self, client: mqtt.Client, rate: int = 50):
        self.client = client
        self.rate   = rate
        self.rng    = np.random.default_rng(0)
        log.warning(
            "Using calibrated fallback simulation.\n"
            "For real industrial data:\n"
            "  git clone https://github.com/petrobras/3W data/3W"
        )

    def _sample_normal(self, t: float) -> dict:
        s = STATS_3W
        # Slow oscillation (pump stroke cycle) + correlated noise
        stroke_phase = np.sin(2 * np.pi * t / 2.0)  # 2-second stroke
        return {
            "pressure_psi":   float(s["P-PDG"]["mean"]*1.45e-4   + stroke_phase*50 + self.rng.normal(0, s["P-PDG"]["std"]*1.45e-4*0.3)),
            "tpt_pressure":   float(s["P-TPT"]["mean"]*1.45e-4   + stroke_phase*43 + self.rng.normal(0, s["P-TPT"]["std"]*1.45e-4*0.3)),
            "temp_c":         float(s["T-TPT"]["mean"]           + self.rng.normal(0, 0.4)),
            "suction_psi":    float(s["P-MON-CKP"]["mean"]*1.45e-4 + self.rng.normal(0, 10)),
            "bearing_temp_c": float(s["T-JUS-CKP"]["mean"]       + self.rng.normal(0, 0.3)),
            "flow_rate":      float(s["QGL"]["mean"]              + self.rng.normal(0, s["QGL"]["std"]*0.2)),
            "vibration_g":    float(0.8 + self.rng.normal(0, 0.05)),
        }

    def _apply_fault(self, frame: dict, fault: str, severity: float) -> dict:
        f = dict(frame)
        if fault == "seal_leak":
            f["pressure_psi"]   *= (1 - 0.30 * severity)
            f["tpt_pressure"]   *= (1 - 0.25 * severity)
            f["bearing_temp_c"] += 10 * severity
        elif fault == "cavitation":
            osc = 300 * severity * np.sin(2 * np.pi * 2.3 * time.time())
            f["pressure_psi"]   += osc
            f["suction_psi"]    += osc * 0.7
            f["vibration_g"]    += abs(osc) * 0.001
        elif fault == "bearing_wear":
            f["bearing_temp_c"] += 15 * severity
            f["temp_c"]         += 8  * severity
            f["pressure_psi"]   *= (1 - 0.08 * severity)
            f["vibration_g"]    += 2.5 * severity * (1 + 0.3 * np.sin(2 * np.pi * 6 * time.time()))
        return f

    def run(self):
        FAULTS = ["seal_leak", "cavitation", "bearing_wear"]
        dt  = 1.0 / self.rate
        t   = 0.0
        fi  = 0

        while True:
            cycle_pos = t % self.FAULT_CYCLE_S

            if cycle_pos < self.FAULT_DURATION_S:
                fault    = FAULTS[fi % len(FAULTS)]
                severity = min(1.0, cycle_pos / (self.FAULT_DURATION_S * 0.5))
            else:
                fault    = "normal"
                severity = 0.0
                if cycle_pos < dt:
                    fi += 1

            frame = self._sample_normal(t)
            if fault != "normal":
                frame = self._apply_fault(frame, fault, severity)

            frame.update({"timestamp": t, "fault_label": fault})
            self.client.publish(TOPIC_RAW, json.dumps(frame), qos=0)

            t += dt
            time.sleep(dt)


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def run(args):
    client = mqtt.Client(client_id="mud_pump_sim")
    client.connect(args.host, args.port, keepalive=60)
    client.loop_start()

    log.info(f"MQTT connected → {args.host}:{args.port} | topic: {TOPIC_RAW}")

    # ── Select data source ────────────────────────────────────────────────────
    if DATASET_3W.exists() and not args.force_synthetic:
        log.info("Using Petrobras 3W real dataset")
        replayer = ThreeWReplayer(client, speed=args.speed)
    elif KAGGLE_CSV.exists() and not args.force_synthetic:
        log.info("Using Kaggle pump sensor dataset")
        replayer = KaggleReplayer(client, speed=args.speed)
    else:
        log.info("Using calibrated synthetic fallback")
        replayer = CalibratedFallback(client)

    replayer.run()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Mud Pump Sensor Simulator / Replayer")
    p.add_argument("--host",            default=MQTT_HOST)
    p.add_argument("--port",            type=int, default=MQTT_PORT)
    p.add_argument("--speed",           type=float, default=10.0, help="Replay speed multiplier")
    p.add_argument("--force-synthetic", action="store_true")
    run(p.parse_args())

"""
inference/edge_inference.py — Fixed v2
=======================================
BUG FIXES:
  ✓ PYTHONPATH=/app set in Dockerfile — cross-module imports work
  ✓ FEATURE_DIM imported from pipeline (not hardcoded)
  ✓ ONNX input name read dynamically from session (not hardcoded "float_input")
  ✓ ae_threshold has safe default even when AE not loaded
  ✓ All except blocks log specific errors
  ✓ Graceful degradation: works with just IF, just AE, or both
"""

import json
import logging
import os
import sys
import time
from dataclasses import dataclass, asdict

import numpy as np
import joblib
import paho.mqtt.client as mqtt

sys.path.insert(0, "/app")  # Docker working dir
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from preprocessing.feature_pipeline import (
    SlidingWindowBuffer, feature_vector_to_array, FEATURE_DIM
)

log = logging.getLogger("edge_inference")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

try:
    import onnxruntime as ort
    ORT_AVAILABLE = True
except ImportError:
    ORT_AVAILABLE = False
    log.warning("onnxruntime not installed — IF ONNX unavailable")

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    log.warning("tensorflow not installed — trying tflite-runtime")
    try:
        import tflite_runtime.interpreter as tflite
        TFLITE_ONLY = True
        TF_AVAILABLE = True
    except ImportError:
        TFLITE_ONLY = False

ARTIFACTS = os.path.join(os.path.dirname(__file__), "..", "model", "artifacts")
MQTT_HOST  = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT  = int(os.getenv("MQTT_PORT", 1883))

TOPIC_RAW    = "mudpump/sensors/raw"
TOPIC_ALERTS = "mudpump/alerts"
TOPIC_FEATS  = "mudpump/features"


@dataclass
class AnomalyAlert:
    timestamp:    float
    anomaly:      bool
    confidence:   float
    if_score:     float
    ae_mse:       float
    ae_threshold: float
    source:       str
    message:      str
    feature_dim:  int = FEATURE_DIM


class EdgeInferenceEngine:

    def __init__(self):
        self.buffer       = SlidingWindowBuffer()
        self.if_mode      = None
        self.ae_mode      = None
        self.ae_threshold = 0.05  # safe default; overwritten after load
        self._load_models()
        self._setup_mqtt()
        log.info(f"Feature dimension: {FEATURE_DIM}")

    def _load_models(self):
        log.info(f"Loading models from {ARTIFACTS} …")

        # ── Isolation Forest ──────────────────────────────────────────────────
        onnx_path   = os.path.join(ARTIFACTS, "isolation_forest.onnx")
        joblib_path = os.path.join(ARTIFACTS, "isolation_forest.joblib")

        if ORT_AVAILABLE and os.path.exists(onnx_path):
            try:
                opts = ort.SessionOptions()
                opts.intra_op_num_threads    = 2
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.if_session   = ort.InferenceSession(onnx_path, sess_options=opts,
                                                          providers=["CPUExecutionProvider"])
                # ✓ FIX: read input name dynamically
                self.if_input_name = self.if_session.get_inputs()[0].name
                self.if_mode       = "onnx"
                log.info(f"IF: ONNX (input='{self.if_input_name}')")
            except Exception as e:
                log.error(f"IF ONNX load failed: {e}")

        if self.if_mode is None and os.path.exists(joblib_path):
            try:
                self.if_pipe = joblib.load(joblib_path)
                self.if_mode = "sklearn"
                log.info("IF: sklearn fallback")
            except Exception as e:
                log.error(f"IF joblib load failed: {e}")

        if self.if_mode is None:
            log.warning("No IF model found — run model/train_models.py first")

        # ── Autoencoder ───────────────────────────────────────────────────────
        tflite_path = os.path.join(ARTIFACTS, "autoencoder_int8.tflite")
        keras_path  = os.path.join(ARTIFACTS, "autoencoder.keras")
        meta_path   = os.path.join(ARTIFACTS, "ae_meta.json")
        scaler_path = os.path.join(ARTIFACTS, "ae_scaler.joblib")

        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            # ✓ FIX: verify FEATURE_DIM matches saved model
            saved_dim = meta.get("feature_dim", FEATURE_DIM)
            if saved_dim != FEATURE_DIM:
                log.error(
                    f"Feature dim mismatch: model expects {saved_dim}, "
                    f"pipeline produces {FEATURE_DIM}. Re-train."
                )
            else:
                self.ae_threshold = meta["threshold"]

        if os.path.exists(scaler_path):
            self.ae_scaler = joblib.load(scaler_path)
        else:
            self.ae_scaler = None

        if TF_AVAILABLE and os.path.exists(tflite_path) and self.ae_scaler:
            try:
                if 'TFLITE_ONLY' in dir() and TFLITE_ONLY:
                    interp = tflite.Interpreter(model_path=tflite_path, num_threads=2)
                else:
                    interp = tf.lite.Interpreter(model_path=tflite_path, num_threads=2)
                interp.allocate_tensors()
                self.ae_interpreter = interp
                self.ae_in_idx  = interp.get_input_details()[0]["index"]
                self.ae_out_idx = interp.get_output_details()[0]["index"]
                self.ae_mode    = "tflite"
                log.info(f"AE: TFLite INT8 (threshold={self.ae_threshold:.6f})")
            except Exception as e:
                log.error(f"TFLite load failed: {e}")

        if self.ae_mode is None and TF_AVAILABLE and os.path.exists(keras_path) and self.ae_scaler:
            try:
                self.ae_model = tf.keras.models.load_model(keras_path)
                self.ae_mode  = "keras"
                log.info(f"AE: Keras full (threshold={self.ae_threshold:.6f})")
            except Exception as e:
                log.error(f"Keras load failed: {e}")

        if self.if_mode is None and self.ae_mode is None:
            log.error("No models loaded. The inference engine will pass all frames through without scoring.")

    def _setup_mqtt(self):
        self.client = mqtt.Client(client_id="edge_inference_v2")
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.on_disconnect = self._on_disconnect
        try:
            self.client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
        except Exception as e:
            log.error(f"MQTT connect failed: {e}. Retrying …")

    def _on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            client.subscribe(TOPIC_RAW, qos=0)
            log.info(f"MQTT connected, subscribed to {TOPIC_RAW}")
        else:
            log.error(f"MQTT connection failed rc={rc}")

    def _on_disconnect(self, client, userdata, rc):
        log.warning(f"MQTT disconnected rc={rc}, reconnecting …")
        time.sleep(2)
        try:
            client.reconnect()
        except Exception as e:
            log.error(f"Reconnect failed: {e}")

    def _on_message(self, client, userdata, msg):
        try:
            frame = json.loads(msg.payload)
            fv    = self.buffer.push(frame)
            if fv is not None:
                self._infer(fv)
        except json.JSONDecodeError as e:
            log.debug(f"JSON parse error: {e}")
        except Exception as e:
            log.error(f"Message processing error: {e}", exc_info=True)

    def _infer(self, fv):
        t0       = time.perf_counter()
        features = feature_vector_to_array(fv).reshape(1, -1)  # (1, FEATURE_DIM)

        if_score   = 0.0
        ae_mse     = 0.0
        if_anomaly = False
        ae_anomaly = False

        # ── Isolation Forest ──────────────────────────────────────────────────
        if self.if_mode == "onnx":
            try:
                out        = self.if_session.run(["label"], {self.if_input_name: features})
                if_score   = float(-out[0][0])
                if_anomaly = if_score > 0
            except Exception as e:
                log.error(f"IF ONNX inference error: {e}")

        elif self.if_mode == "sklearn":
            try:
                if_score   = float(-self.if_pipe.decision_function(features)[0])
                if_anomaly = self.if_pipe.predict(features)[0] == -1
            except Exception as e:
                log.error(f"IF sklearn inference error: {e}")

        # ── Autoencoder ───────────────────────────────────────────────────────
        if self.ae_mode in ("tflite",) and self.ae_scaler:
            try:
                xs = self.ae_scaler.transform(features).astype(np.float32)
                self.ae_interpreter.set_tensor(self.ae_in_idx, xs)
                self.ae_interpreter.invoke()
                recon      = self.ae_interpreter.get_tensor(self.ae_out_idx)
                ae_mse     = float(np.mean((xs - recon) ** 2))
                ae_anomaly = ae_mse > self.ae_threshold
            except Exception as e:
                log.error(f"TFLite inference error: {e}")

        elif self.ae_mode == "keras" and self.ae_scaler:
            try:
                xs         = self.ae_scaler.transform(features).astype(np.float32)
                recon      = self.ae_model.predict(xs, verbose=0)
                ae_mse     = float(np.mean((xs - recon) ** 2))
                ae_anomaly = ae_mse > self.ae_threshold
            except Exception as e:
                log.error(f"Keras inference error: {e}")

        # ── Ensemble ──────────────────────────────────────────────────────────
        if if_anomaly and ae_anomaly:
            anomaly, confidence, source = True,  1.00, "ensemble"
        elif if_anomaly:
            anomaly, confidence, source = True,  0.70, "isolation_forest"
        elif ae_anomaly:
            anomaly, confidence, source = True,  0.60, "autoencoder"
        else:
            anomaly, confidence, source = False, 0.00, "none"

        lat_ms = (time.perf_counter() - t0) * 1000

        alert = AnomalyAlert(
            timestamp    = fv.window_end_ts,
            anomaly      = anomaly,
            confidence   = confidence,
            if_score     = if_score,
            ae_mse       = ae_mse,
            ae_threshold = self.ae_threshold,
            source       = source,
            message      = self._alert_message(anomaly, fv),
        )

        self.client.publish(TOPIC_ALERTS, json.dumps(asdict(alert)), qos=1)
        self.client.publish(TOPIC_FEATS,  json.dumps({
            "timestamp":  fv.window_end_ts,
            "pressure_psi": fv.p_pdg_mean,
            "temp_c":       fv.t_tpt_mean,
            "bearing_temp": fv.t_jus_mean,
            "delta_p":      fv.delta_p_mean,
            "flow_rate":    fv.flow_mean,
            "vib_rms":      fv.vib_rms,
            "vib_kurtosis": fv.vib_kurtosis,
            "fft_freqs":    fv.fft_freqs,
            "fft_mags":     fv.fft_mags,
            "p_t_corr":     fv.p_t_corr,
        }), qos=0)

        if anomaly:
            log.warning(f"⚠  ANOMALY | {source} | conf={confidence:.0%} | IF={if_score:.3f} | AE={ae_mse:.5f} | {lat_ms:.1f}ms")
        else:
            log.debug(f"OK | lat={lat_ms:.1f}ms")

    @staticmethod
    def _alert_message(anomaly: bool, fv) -> str:
        if not anomaly:
            return "Normal operation"
        hints = []
        if fv.vib_kurtosis > 3.0:
            hints.append("kurtosis spike — bearing wear")
        if fv.p_pdg_min < fv.p_pdg_mean * 0.70:
            hints.append("pressure drop — seal leak")
        if fv.delta_p_std > fv.delta_p_mean * 0.15:
            hints.append("differential oscillation — cavitation")
        if fv.t_jus_delta > 5.0:
            hints.append("temperature rise — thermal fault")
        return "Anomaly: " + ("; ".join(hints) or "unknown fault pattern")

    def run(self):
        log.info("Edge inference engine running …")
        self.client.loop_forever()


if __name__ == "__main__":
    EdgeInferenceEngine().run()

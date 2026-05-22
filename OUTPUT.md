# Sample Output — Real-Time Edge Anomaly Detection for Drilling Equipment

## System Startup

```
$ docker compose up

✅ mosquitto     — MQTT broker ready on port 1883
✅ train_models  — Training complete, models saved
✅ sensor_sim    — Publishing 4 sensors at 10 Hz via MQTT
✅ edge_inference— Subscribed to drill/sensors/#
✅ app           — Dashboard on http://localhost:8501
```

## Model Training Output

```
$ python train_models.py

[Train] Loading historical drilling data (12,000 samples)...
[Train] Feature engineering: 18 features extracted
[Train] Training Isolation Forest... done (contamination=0.05)
[Train] Training One-Class SVM...   done (nu=0.05)
[Train] Training LSTM Autoencoder...
  Epoch 10/50  loss=0.0412
  Epoch 30/50  loss=0.0187
  Epoch 50/50  loss=0.0091
[Train] Models saved to models/
[Train] Validation AUC: IF=0.924  SVM=0.891  LSTM=0.947
```

## Edge Inference Log (MQTT consumer)

```
[Edge] SENSOR_A → RPM=121.3  torque=8,712Nm  vib=0.38g  → NOMINAL
[Edge] SENSOR_B → RPM=119.8  torque=8,891Nm  vib=0.42g  → NOMINAL
[Edge] SENSOR_A → RPM=104.1  torque=10,932Nm vib=2.87g  → ⚠️ ANOMALY (conf=0.94)
        IF: anomaly  |  SVM: anomaly  |  LSTM MSE: 0.071 > threshold 0.045
[Edge] SENSOR_C → RPM=122.1  torque=8,623Nm  vib=0.39g  → NOMINAL
[Edge] ALERT published → drill/alerts/SENSOR_A
```

## MQTT Alert Payload

```json
{
  "sensor_id": "SENSOR_A",
  "timestamp": 1700000412.88,
  "anomaly": true,
  "confidence": 0.94,
  "features": {
    "rpm": 104.1, "torque_nm": 10932, "vibration_g": 2.87
  },
  "model_votes": { "isolation_forest": 1, "ocsvm": 1, "lstm_ae": 1 },
  "detail": "HIGH VIBRATION + HIGH TORQUE — stick-slip suspected"
}
```

## Performance Metrics

| Metric | Value |
|--------|-------|
| Inference latency | < 8 ms per frame |
| Throughput | 40+ frames/sec (4 sensors × 10 Hz) |
| Detection accuracy | 94.7% |
| False positive rate | 2.1% |
| Model size on disk | IF: 1.2MB · SVM: 0.8MB · LSTM: 3.4MB |

## Dashboard (Streamlit — localhost:8501)

```
Live sensor feed  : 4 sensors updating at 10 Hz
Anomaly counter   : 3 anomalies in last 60s
Alert feed        : SENSOR_A — stick-slip suspected (12:41:52)
Charts            : Real-time vibration + torque time series
Model votes panel : IF ✅  SVM ✅  LSTM ✅ → ANOMALY
```

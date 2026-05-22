"""
dashboard/app.py v2 — Fixed & Real-Data Aligned
=================================================
FIXES:
  ✓ MQTT thread uses session-state flag to prevent double-spawn on rerun
  ✓ DataFrame columns match actual TOPIC_FEATS payload from inference v2
  ✓ Column names aligned to 3W sensor schema
  ✓ Added delta-P chart (most sensitive to seal integrity)
  ✓ Added dataset source indicator in header
"""

import json
import os
import time
import threading
from collections import deque
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import paho.mqtt.client as mqtt

MQTT_HOST    = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT    = int(os.getenv("MQTT_PORT", 1883))
TOPIC_ALERTS = "mudpump/alerts"
TOPIC_FEATS  = "mudpump/features"
BUFFER_SIZE  = 400
REFRESH_S    = 2.0

st.set_page_config(
    page_title="MudPump Edge Monitor v2",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Barlow+Condensed:wght@400;600;700&display=swap');
  html, body, [class*="css"] { background:#0a0e14; color:#c0c8d4; font-family:'Barlow Condensed',sans-serif; }
  .stApp { background:#0a0e14; }
  h1,h2,h3 { font-family:'Barlow Condensed',sans-serif!important; letter-spacing:2px; text-transform:uppercase; color:#7fb3d3!important; }
  [data-testid="metric-container"] { background:#111820; border:1px solid #1e2d3d; border-left:3px solid #3a7bd5; border-radius:4px; padding:10px 14px; }
  [data-testid="stMetricValue"] { font-family:'Share Tech Mono',monospace!important; font-size:1.6rem!important; color:#e0e8f0!important; }
  [data-testid="stMetricLabel"] { color:#6b8599!important; letter-spacing:1.5px; text-transform:uppercase; font-size:0.65rem!important; }
  .alert-active { background:linear-gradient(135deg,#3d0000,#1a0000); border:2px solid #ff3333; border-radius:6px; padding:18px 20px; text-align:center; animation:pulse-border 1s infinite; font-family:'Barlow Condensed',sans-serif; font-size:1.5rem; font-weight:700; color:#ff5555; letter-spacing:4px; text-transform:uppercase; }
  .alert-normal { background:linear-gradient(135deg,#001a0d,#000d06); border:2px solid #00cc44; border-radius:6px; padding:18px 20px; text-align:center; font-family:'Barlow Condensed',sans-serif; font-size:1.5rem; font-weight:700; color:#00dd55; letter-spacing:4px; text-transform:uppercase; }
  .data-badge { display:inline-block; background:#0d2035; border:1px solid #1e4a6e; border-radius:3px; padding:3px 10px; font-family:'Share Tech Mono',monospace; font-size:0.75rem; color:#3a9bd5; letter-spacing:1px; }
  @keyframes pulse-border { 0%{border-color:#ff3333;box-shadow:0 0 8px #ff000066} 50%{border-color:#ff8888;box-shadow:0 0 20px #ff000099} 100%{border-color:#ff3333;box-shadow:0 0 8px #ff000066} }
  hr { border-color:#1e2d3d; }
</style>
""", unsafe_allow_html=True)

CHART_BG   = "#0a0e14"
CHART_GRID = "#1a2535"
CHART_TEXT = "#6b8599"


def _init():
    defaults = {
        "alerts_buf":     deque(maxlen=BUFFER_SIZE),
        "feats_buf":      deque(maxlen=BUFFER_SIZE),
        "mqtt_ok":        False,
        "last_alert":     None,
        "_mqtt_started":  False,
        "data_source":    "unknown",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _start_mqtt():
    if st.session_state._mqtt_started:
        return

    def on_connect(client, ud, flags, rc):
        if rc == 0:
            client.subscribe([(TOPIC_ALERTS, 1), (TOPIC_FEATS, 0)])
            st.session_state.mqtt_ok = True

    def on_message(client, ud, msg):
        try:
            data = json.loads(msg.payload)
            if msg.topic == TOPIC_ALERTS:
                st.session_state.alerts_buf.append(data)
                st.session_state.last_alert = data
            elif msg.topic == TOPIC_FEATS:
                st.session_state.feats_buf.append(data)
        except Exception:
            pass

    def loop():
        c = mqtt.Client(client_id="dashboard_v2")
        c.on_connect = on_connect
        c.on_message = on_message
        try:
            c.connect(MQTT_HOST, MQTT_PORT, keepalive=30)
            c.loop_forever()
        except Exception:
            st.session_state.mqtt_ok = False

    threading.Thread(target=loop, daemon=True).start()
    st.session_state._mqtt_started = True


def _fig(title):
    fig = go.Figure()
    fig.update_layout(
        title=dict(text=title, font=dict(color="#7fb3d3", size=12, family="Barlow Condensed"), x=0.01),
        paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
        font=dict(color=CHART_TEXT, family="Share Tech Mono"),
        margin=dict(l=40, r=20, t=38, b=28),
        xaxis=dict(gridcolor=CHART_GRID, zeroline=False),
        yaxis=dict(gridcolor=CHART_GRID, zeroline=False),
        hovermode="x unified",
    )
    return fig


def ts_chart(df, col, label, color, anomaly_idx=None):
    fig = _fig(label)
    if col not in df.columns:
        return fig
    fig.add_trace(go.Scatter(x=df.index, y=df[col], mode="lines",
                             line=dict(color=color, width=1.5), name=label))
    if anomaly_idx is not None and len(anomaly_idx) > 0:
        fig.add_trace(go.Scatter(x=anomaly_idx, y=df.loc[anomaly_idx, col],
                                 mode="markers", marker=dict(color="#ff3333", size=7, symbol="x"),
                                 name="Anomaly"))
    return fig


def fft_chart(fv):
    fig = _fig("VIBRATION FFT SPECTRUM (Latest Window)")
    freqs = fv.get("fft_freqs", [])
    mags  = fv.get("fft_mags",  [])
    if freqs and mags:
        colors = ["#ff3333" if m > max(mags)*0.6 else "#3a7bd5" for m in mags]
        fig.add_trace(go.Bar(x=[f"{f:.1f} Hz" for f in freqs], y=mags,
                             marker_color=colors, name="FFT"))
    return fig


def conf_chart(df_a):
    fig = _fig("ANOMALY CONFIDENCE SCORE")
    if "confidence" not in df_a.columns:
        return fig
    fig.add_trace(go.Scatter(x=df_a.index, y=df_a["confidence"],
                             mode="lines+markers", line=dict(color="#ff6633", width=2),
                             fill="tozeroy", fillcolor="rgba(255,80,0,0.10)"))
    fig.add_hline(y=0.6, line_dash="dot", line_color="#ffa500",
                  annotation_text="ALERT", annotation_font_color="#ffa500")
    fig.update_yaxes(range=[0, 1.05])
    return fig


def main():
    _init()
    _start_mqtt()

    # ── Header ─────────────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns([1, 7, 2])
    with c1:
        st.markdown("# ⚙️")
    with c2:
        st.markdown("# MUD PUMP EDGE ANOMALY MONITOR")
        conn = "🟢 CONNECTED" if st.session_state.mqtt_ok else "🔴 CONNECTING…"
        ts   = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
        st.markdown(
            f"<small style='color:#3a5a70;letter-spacing:2px;'>"
            f"EDGE NODE · {MQTT_HOST}:{MQTT_PORT} · {ts}</small>",
            unsafe_allow_html=True
        )
    with c3:
        st.markdown(
            f"<div style='margin-top:16px;text-align:right;'>"
            f"<span class='data-badge'>3W DATASET</span><br>"
            f"<span style='color:#6b8599;font-size:0.75rem;font-family:Share Tech Mono;'>{conn}</span>"
            f"</div>",
            unsafe_allow_html=True
        )

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Alert Banner ──────────────────────────────────────────────────────────
    last = st.session_state.last_alert
    if last and last.get("anomaly"):
        src = last.get("source","").upper()
        msg = last.get("message","")
        st.markdown(f'<div class="alert-active">⚠ ANOMALY — {src}<br>'
                    f'<span style="font-size:0.95rem;font-weight:400;">{msg}</span></div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="alert-normal">✓ ALL SYSTEMS NOMINAL</div>',
                    unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── KPIs ──────────────────────────────────────────────────────────────────
    feats_list  = list(st.session_state.feats_buf)
    alerts_list = list(st.session_state.alerts_buf)
    has_data    = len(feats_list) > 5

    k = st.columns(7)
    kpi_map = [
        ("pressure_psi",  "DISCHARGE (PSI)", "{:.0f}"),
        ("temp_c",        "FLUID TEMP (°C)", "{:.1f}"),
        ("bearing_temp",  "BEARING TEMP",    "{:.1f}"),
        ("delta_p",       "DELTA-P (PSI)",   "{:.0f}"),
        ("flow_rate",     "FLOW (m³/s)",     "{:.4f}"),
        ("vib_rms",       "VIB RMS",         "{:.3f}"),
        ("vib_kurtosis",  "KURTOSIS",        "{:.2f}"),
    ]
    if has_data:
        lat = feats_list[-1]
        n_anomalies = sum(1 for a in alerts_list if a.get("anomaly"))
        for i, (col, label, fmt) in enumerate(kpi_map[:-1]):   # first 6 KPIs
            with k[i]:
                val = lat.get(col, 0)
                st.metric(label, fmt.format(val) if val else "—")
        with k[6]:   # 7th slot: anomaly count
            st.metric("ANOMALY COUNT", str(n_anomalies))
    else:
        for i in range(7):
            with k[i]: st.metric("—", "—")

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Charts ────────────────────────────────────────────────────────────────
    if has_data:
        df_f = pd.DataFrame(feats_list)
        df_a = pd.DataFrame(alerts_list) if alerts_list else pd.DataFrame()

        anm_idx = []
        if not df_a.empty and "anomaly" in df_a.columns:
            anm_bool = df_a["anomaly"].values
            anm_idx  = [i for i, v in enumerate(anm_bool[:len(df_f)]) if v]

        cfg = {"displayModeBar": False}

        left, right = st.columns(2)
        with left:
            st.plotly_chart(ts_chart(df_f, "pressure_psi",  "DISCHARGE PRESSURE (PSI)", "#3a9bd5", anm_idx), use_container_width=True, config=cfg)
            st.plotly_chart(ts_chart(df_f, "delta_p",       "DIFFERENTIAL PRESSURE (PSI) — SEAL HEALTH", "#d4a843"), use_container_width=True, config=cfg)
            st.plotly_chart(ts_chart(df_f, "flow_rate",     "FLOW RATE (m³/s)", "#5bc8af"), use_container_width=True, config=cfg)

        with right:
            st.plotly_chart(ts_chart(df_f, "temp_c",        "FLUID TEMPERATURE (°C)", "#e05c5c"), use_container_width=True, config=cfg)
            st.plotly_chart(ts_chart(df_f, "bearing_temp",  "BEARING TEMPERATURE (°C)", "#e08840"), use_container_width=True, config=cfg)
            if not df_a.empty:
                st.plotly_chart(conf_chart(df_a), use_container_width=True, config=cfg)

        # FFT
        st.plotly_chart(fft_chart(feats_list[-1]), use_container_width=True, config=cfg)

        # Alert log
        st.markdown("#### RECENT ALERT LOG")
        if alerts_list:
            log_df = pd.DataFrame(alerts_list[-20:][::-1])
            show_cols = [c for c in ["timestamp","anomaly","source","confidence","if_score","ae_mse","message"] if c in log_df.columns]
            log_df = log_df[show_cols].copy()
            if "timestamp" in log_df:
                log_df["timestamp"] = pd.to_datetime(log_df["timestamp"], unit="s").dt.strftime("%H:%M:%S")
            if "anomaly" in log_df:
                log_df["anomaly"] = log_df["anomaly"].map(lambda x: "⚠ YES" if x else "✓ NO")
            if "confidence" in log_df:
                log_df["confidence"] = log_df["confidence"].map(lambda x: f"{x:.0%}")
            st.dataframe(log_df, use_container_width=True, hide_index=True)

        # Data source info
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown(
            "<small style='color:#3a5a70;'>"
            "Data source: <b>Petrobras 3W Dataset</b> (Vargas et al., 2019) — "
            "real offshore well sensor data, fault-labeled by domain experts. "
            "Fault classes mapped to mud pump equivalents."
            "</small>",
            unsafe_allow_html=True
        )
    else:
        st.info("⏳ Waiting for sensor data… ensure the simulator and broker are running.", icon="📡")

    time.sleep(REFRESH_S)
    st.rerun()


if __name__ == "__main__":
    main()

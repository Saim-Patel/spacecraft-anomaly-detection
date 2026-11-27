import argparse
import os
import sys
import time

# Ensure project root is in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Auto-ensure labels and telemetry channels on cloud deployments
try:
    from download_data import download_and_extract
    data_dir = os.path.join(project_root, "data")
    labels_file = os.path.join(data_dir, "labeled_anomalies.csv")
    train_dir = os.path.join(data_dir, "train")
    if not (os.path.exists(labels_file) and os.path.exists(train_dir)):
        with st.spinner("🛰️ Initializing NASA Telemetry dataset on cloud..."):
            download_and_extract()
except Exception as e:
    pass

import numpy as np
import torch
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.model import LSTMAutoEncoder
from src.utils import load_channel, load_labels, create_sequences, scale_sequences, build_ground_truth_mask

# Set high-tech dark space theme
st.set_page_config(page_title="NASA Spacecraft Anomaly Simulator", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .main { background-color: #0b0f19; color: #e2e8f0; }
    .stMetric { background-color: #1e293b; padding: 12px; border-radius: 8px; border: 1px solid #334155; }
    div[data-testid="stMetricValue"] { font-size: 1.5rem; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

st.title("🛰️ NASA Spacecraft Anomaly Detection — Mission Control Simulator")
st.caption("⚡ High-performance live telemetry playback & real-time LSTM auto-encoder inference for **SMAP** & **MSL (Curiosity)**.")

# State initialization
if "is_running" not in st.session_state:
    st.session_state.is_running = False
if "current_step" not in st.session_state:
    st.session_state.current_step = 100
if "last_selection" not in st.session_state:
    st.session_state.last_selection = ""

# Sidebar controls
st.sidebar.header("🎯 Mission & Channel")
spacecraft = st.sidebar.selectbox("Spacecraft", ["msl", "smap"], index=0)

labels_df = load_labels(data_dir="data", dataset=spacecraft)
available_channels = labels_df["chan_id"].tolist()
channel_id = st.sidebar.selectbox(f"Telemetry Channel ({len(available_channels)} total)", available_channels, index=0)

# Reset if channel changed
selection_key = f"{spacecraft}_{channel_id}"
if st.session_state.last_selection != selection_key:
    st.session_state.current_step = 100
    st.session_state.last_selection = selection_key
    st.session_state.is_running = False

# Simulation control buttons
st.sidebar.markdown("---")
st.sidebar.header("🕹️ Simulation Controls")
c_b1, c_b2, c_b3 = st.sidebar.columns(3)
if c_b1.button("▶️ Play", use_container_width=True):
    st.session_state.is_running = True
if c_b2.button("⏸️ Pause", use_container_width=True):
    st.session_state.is_running = False
if c_b3.button("🔄 Reset", use_container_width=True):
    st.session_state.current_step = 100
    st.session_state.is_running = False

step_stride = st.sidebar.slider("Simulation Step Stride", 1, 25, 5, step=1)
viewport_window = st.sidebar.slider("Telemetry Window (Timesteps)", 50, 600, 250, step=25)

# Fast cached data & scoring pipeline
@st.cache_resource
def get_cached_model(sc):
    model_path = os.path.join("models", f"{sc}_M-6_lstm.pt" if sc == "msl" else f"{sc}_P-1_lstm.pt")
    if not os.path.exists(model_path):
        candidates = [os.path.join("models", f) for f in os.listdir("models") if f.startswith(f"{sc}_") and f.endswith(".pt")]
        model_path = candidates[0] if candidates else None
    if not model_path:
        return None, None
    cp = torch.load(model_path, map_location="cpu", weights_only=False)
    m = LSTMAutoEncoder(input_dim=cp["input_dim"])
    m.load_state_dict(cp["model_state_dict"])
    m.eval()
    return m, cp["seq_len"]

model, seq_len = get_cached_model(spacecraft)

@st.cache_data
def get_processed_telemetry(sc, chan):
    test_arr = load_channel(chan, split="test", data_dir="data")
    labels = load_labels(data_dir="data", dataset=sc)
    row = labels[labels["chan_id"] == chan].iloc[0]
    gt = build_ground_truth_mask(len(test_arr), row["anomaly_sequences"])
    
    # Fast windowing
    seqs = create_sequences(test_arr, seq_len=100, step=1)
    seq_scaled, _ = scale_sequences(seqs)
    
    with torch.no_grad():
        x = torch.tensor(seq_scaled, dtype=torch.float32)
        recon = model(x)
        raw_scores = ((recon - x) ** 2).mean(dim=(1, 2)).numpy()
        
    thresh = float(np.percentile(raw_scores, 95.0))
    padded_scores = np.concatenate([np.zeros(99), raw_scores])
    return test_arr[:, 0], gt, padded_scores, thresh, row["anomaly_sequences"]

sensor_signal, ground_truth, anomaly_scores, threshold_val, anomaly_intervals = get_processed_telemetry(spacecraft, channel_id)

total_steps = len(sensor_signal)
st.sidebar.markdown(f"**Total Sensor Points:** `{total_steps}`")

# Timeline scrubber
scrub_step = st.sidebar.slider("Timeline Position (Scrub)", 100, total_steps - 1, st.session_state.current_step)
if scrub_step != st.session_state.current_step and not st.session_state.is_running:
    st.session_state.current_step = scrub_step

curr_t = st.session_state.current_step

# Fast Status Cards
val = sensor_signal[curr_t]
err = anomaly_scores[curr_t]
is_flag = err > threshold_val
is_jpl = bool(ground_truth[curr_t])

col1, col2, col3, col4 = st.columns(4)
col1.metric("Telemetry Value", f"{val:.4f}", help="Current reading from spacecraft sensor")
col2.metric("LSTM Error (MSE)", f"{err:.4f}", delta=f"{err - threshold_val:+.3f}" if is_flag else "Normal", delta_color="inverse")

if is_flag:
    col3.error("🚨 ANOMALY DETECTED")
else:
    col3.success("🟢 NOMINAL STATE")

if is_jpl:
    col4.warning("⚠️ NASA JPL Verified Event")
else:
    col4.info("JPL Label: Normal")

# High-performance Plotly Visuals
win_start = max(0, curr_t - viewport_window)
t_axis = np.arange(win_start, curr_t + 1)
win_val = sensor_signal[win_start:curr_t + 1]
win_err = anomaly_scores[win_start:curr_t + 1]

fig = make_subplots(
    rows=2, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    subplot_titles=(
        f"Live Telemetry Stream: {spacecraft.upper()} - Channel {channel_id} (Window [{win_start} : {curr_t}])",
        "LSTM Reconstruction Anomaly Score (MSE) & Threshold"
    )
)

# Signal trace
fig.add_trace(
    go.Scatter(x=t_axis, y=win_val, mode="lines", name="Telemetry Signal", line=dict(color="#38bdf8", width=2)),
    row=1, col=1
)

# Highlight active point
fig.add_trace(
    go.Scatter(
        x=[curr_t], y=[val],
        mode="markers",
        name="Current Head",
        marker=dict(size=12, color="#ef4444" if is_flag else "#22c55e", symbol="circle")
    ),
    row=1, col=1
)

# Anomaly Error trace
fig.add_trace(
    go.Scatter(x=t_axis, y=win_err, mode="lines", name="LSTM Error", line=dict(color="#4ade80", width=2)),
    row=2, col=1
)

# Threshold horizontal line
fig.add_trace(
    go.Scatter(
        x=[win_start, curr_t], y=[threshold_val, threshold_val],
        mode="lines", name=f"Threshold ({threshold_val:.2f})",
        line=dict(color="#f87171", dash="dash", width=1.5)
    ),
    row=2, col=1
)

# JPL Ground Truth Anomaly Shading
for s_win, e_win in anomaly_intervals:
    if e_win >= win_start and s_win <= curr_t:
        fig.add_vrect(
            x0=max(s_win, win_start), x1=min(e_win, curr_t),
            fillcolor="#f59e0b", opacity=0.25, line_width=0,
            annotation_text="JPL Anomaly", annotation_position="top left",
            row="all", col=1
        )

fig.update_layout(
    height=480,
    margin=dict(l=20, r=20, t=40, b=20),
    template="plotly_dark",
    plot_bgcolor="#0f172a",
    paper_bgcolor="#0b0f19",
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)

st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# Continuous auto-advance loop
if st.session_state.is_running:
    if curr_t + step_stride < total_steps:
        st.session_state.current_step += step_stride
        st.rerun()
    else:
        st.session_state.is_running = False
        st.success("Telemetry playback completed.")

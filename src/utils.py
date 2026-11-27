import ast
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_labels(data_dir="data", dataset="smap"):
    """Load expert-labeled anomaly metadata for SMAP or MSL."""
    labels_path = os.path.join(data_dir, "labeled_anomalies.csv")
    if not os.path.exists(labels_path):
        raise FileNotFoundError(
            f"Missing {labels_path}. Run `python download_data.py` first."
        )
    df = pd.read_csv(labels_path)
    df = df[df["spacecraft"].str.lower() == dataset.lower()].copy()
    df["anomaly_sequences"] = df["anomaly_sequences"].apply(ast.literal_eval)
    return df


def load_channel(chan_id, split="train", data_dir="data"):
    """Load a single telemetry channel .npy file (timesteps x features)."""
    path = os.path.join(data_dir, split, f"{chan_id}.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Channel file not found: {path}")
    return np.load(path).astype(np.float32)


def create_sequences(data, seq_len=100, step=1):
    """Create overlapping sliding-window sequences of shape (num_seq, seq_len, num_features)."""
    if len(data) < seq_len:
        return np.empty((0, seq_len, data.shape[1]), dtype=np.float32)
    num_samples = (len(data) - seq_len) // step + 1
    sequences = np.stack([data[i * step : i * step + seq_len] for i in range(num_samples)])
    return sequences


def scale_sequences(sequences, scaler=None):
    """Standardize 3D sequence arrays (num_seq, seq_len, num_features)."""
    n_seq, seq_len, n_feat = sequences.shape
    flat = sequences.reshape(-1, n_feat)
    if scaler is None:
        scaler = StandardScaler()
        flat_scaled = scaler.fit_transform(flat)
    else:
        flat_scaled = scaler.transform(flat)
    return flat_scaled.reshape(n_seq, seq_len, n_feat), scaler


def build_ground_truth_mask(num_timesteps, anomaly_sequences):
    """Create a binary 1D mask of length num_timesteps for expert-labeled anomaly intervals."""
    mask = np.zeros(num_timesteps, dtype=np.int32)
    for start, end in anomaly_sequences:
        s = max(0, int(start))
        e = min(num_timesteps, int(end) + 1)
        mask[s:e] = 1
    return mask

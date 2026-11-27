import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_telemetry(series_path):
    """Load a telemetry CSV file and return a NumPy array (timesteps x features)."""
    df = pd.read_csv(series_path)
    # Assume the first column is a timestamp; drop it for modeling
    if df.shape[1] > 1:
        data = df.iloc[:, 1:].values
    else:
        data = df.values
    return data.astype(np.float32)

def create_sequences(data, seq_len=100, step=1):
    """Create overlapping sequences for training.
    Returns:
        X: array of shape (num_seq, seq_len, num_features)
    """
    num_samples = (len(data) - seq_len) // step + 1
    sequences = np.stack([
        data[i*step:i*step+seq_len]
        for i in range(num_samples)
    ])
    return sequences

def scale_data(train_data, val_data=None):
    """Standardize features using training data statistics.
    Returns scaled train and optional val data, plus the scaler.
    """
    scaler = StandardScaler()
    # Flatten to 2D for fitting
    n_samples, seq_len, n_feat = train_data.shape
    train_flat = train_data.reshape(-1, n_feat)
    scaler.fit(train_flat)
    train_scaled = scaler.transform(train_flat).reshape(n_samples, seq_len, n_feat)
    if val_data is not None:
        n_samples_v, _, _ = val_data.shape
        val_flat = val_data.reshape(-1, n_feat)
        val_scaled = scaler.transform(val_flat).reshape(n_samples_v, seq_len, n_feat)
        return train_scaled, val_scaled, scaler
    return train_scaled, scaler

import argparse
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from src.utils import load_telemetry, create_sequences, scale_data
from src.model import LSTMAutoEncoder

def compute_anomaly_scores(model, data_loader, device):
    model.eval()
    scores = []
    with torch.no_grad():
        for batch in data_loader:
            x = batch[0].to(device)
            recon = model(x)
            # MSE per sequence
            mse = ((recon - x) ** 2).mean(dim=(1,2)).cpu().numpy()
            scores.extend(mse)
    return np.array(scores)

def main():
    parser = argparse.ArgumentParser(description="Detect anomalies using a trained LSTM auto‑encoder")
    parser.add_argument("--dataset", choices=["smap", "msl"], required=True, help="Dataset to run detection on")
    parser.add_argument("--model", required=True, help="Path to trained model .pt file")
    parser.add_argument("--seq_len", type=int, default=100, help="Sequence length used during training")
    parser.add_argument("--threshold", type=float, default=None, help="Anomaly threshold (if omitted, use 95th percentile of training reconstruction error)")
    args = parser.parse_args()

    # Load model checkpoint
    checkpoint = torch.load(args.model, map_location='cpu')
    input_dim = checkpoint['model_state_dict']['output_layer.weight'].shape[1]
    model = LSTMAutoEncoder(input_dim=input_dim)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    data_dir = os.path.join('data', args.dataset)
    series_files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.csv')]
    all_data = []
    for f in series_files:
        arr = load_telemetry(f)
        all_data.append(arr)
    data = np.concatenate(all_data, axis=0)
    sequences = create_sequences(data, seq_len=args.seq_len)
    # Scale using saved scaler
    scaler = checkpoint['scaler']
    # Apply scaler manually (StandardScaler expects 2‑D)
    n_seq, seq_len, n_feat = sequences.shape
    flat = sequences.reshape(-1, n_feat)
    flat_scaled = scaler.transform(flat)
    seq_scaled = flat_scaled.reshape(n_seq, seq_len, n_feat)
    tensor = torch.tensor(seq_scaled, dtype=torch.float32)
    loader = DataLoader(TensorDataset(tensor), batch_size=64, shuffle=False)

    scores = compute_anomaly_scores(model, loader, device)
    if args.threshold is None:
        threshold = np.percentile(scores, 95)
    else:
        threshold = args.threshold
    anomalies = np.where(scores > threshold)[0]
    print(f"Detected {len(anomalies)} anomalous sequences (threshold={threshold:.4f})")

    # Plot first few anomalies
    out_dir = 'output'
    os.makedirs(out_dir, exist_ok=True)
    for idx in anomalies[:5]:
        seq = seq_scaled[idx]
        plt.figure(figsize=(10,4))
        for ch in range(seq.shape[1]):
            plt.plot(seq[:, ch], alpha=0.5)
        plt.title(f"Anomalous sequence {idx}")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{args.dataset}_anomaly_{idx}.png"))
        plt.close()
    print(f"Plots saved to {out_dir}/")

if __name__ == "__main__":
    main()

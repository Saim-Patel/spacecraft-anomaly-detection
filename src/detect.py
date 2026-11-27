import argparse
import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

from src.model import LSTMAutoEncoder
from src.utils import (
    build_ground_truth_mask,
    create_sequences,
    load_channel,
    load_labels,
    scale_sequences,
)


def compute_anomaly_scores(model, data_loader, device):
    model.eval()
    scores = []
    with torch.no_grad():
        for (x,) in data_loader:
            x = x.to(device)
            recon = model(x)
            mse = ((recon - x) ** 2).mean(dim=(1, 2)).cpu().numpy()
            scores.extend(mse)
    return np.array(scores)


def main():
    parser = argparse.ArgumentParser(description="Detect spacecraft anomalies and evaluate against JPL labels")
    parser.add_argument("--dataset", choices=["smap", "msl"], required=True)
    parser.add_argument("--model", required=True, help="Path to trained .pt checkpoint")
    parser.add_argument("--channel", type=str, default=None, help="Channel ID to evaluate (defaults to first channel)")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--threshold_pct", type=float, default=95.0, help="Percentile threshold for anomaly flagging")
    args = parser.parse_args()

    checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
    seq_len = checkpoint["seq_len"]
    input_dim = checkpoint["input_dim"]
    scaler = checkpoint["scaler"]

    model = LSTMAutoEncoder(input_dim=input_dim)
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    labels_df = load_labels(args.data_dir, args.dataset)
    chan_id = args.channel or checkpoint.get("channel") or labels_df.iloc[0]["chan_id"]
    row = labels_df[labels_df["chan_id"] == chan_id].iloc[0]

    test_arr = load_channel(chan_id, split="test", data_dir=args.data_dir)
    seqs = create_sequences(test_arr, seq_len=seq_len, step=1)
    seq_scaled, _ = scale_sequences(seqs, scaler=scaler)

    loader = DataLoader(TensorDataset(torch.tensor(seq_scaled, dtype=torch.float32)), batch_size=64, shuffle=False)
    scores = compute_anomaly_scores(model, loader, device)

    threshold = np.percentile(scores, args.threshold_pct)
    pred_seq = (scores > threshold).astype(np.int32)

    # Align sequence predictions to the end timestep of each window
    gt_mask = build_ground_truth_mask(len(test_arr), row["anomaly_sequences"])
    gt_seq = gt_mask[seq_len - 1 :]

    precision = precision_score(gt_seq, pred_seq, zero_division=0)
    recall = recall_score(gt_seq, pred_seq, zero_division=0)
    f1 = f1_score(gt_seq, pred_seq, zero_division=0)

    print(f"Channel: {chan_id} ({args.dataset.upper()})")
    print(f"Threshold ({args.threshold_pct}th pct): {threshold:.4f}")
    print(f"Flagged {pred_seq.sum()} / {len(pred_seq)} windows")
    print(f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")

    os.makedirs("output", exist_ok=True)
    plt.figure(figsize=(12, 4))
    plt.plot(scores, label="Reconstruction MSE", linewidth=1.0)
    plt.axhline(threshold, color="red", linestyle="--", label=f"Threshold ({threshold:.3f})")
    for start, end in row["anomaly_sequences"]:
        s = max(0, start - (seq_len - 1))
        e = max(0, end - (seq_len - 1))
        if e > 0:
            plt.axvspan(s, e, color="orange", alpha=0.3, label="JPL Labeled Anomaly")
    # Deduplicate legend entries
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys())
    plt.title(f"{args.dataset.upper()} Channel {chan_id} - Anomaly Detection")
    plt.xlabel("Window Index")
    plt.ylabel("Reconstruction Error (MSE)")
    plt.tight_layout()
    out_path = os.path.join("output", f"{args.dataset}_{chan_id}_anomalies.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()

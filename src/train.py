import argparse
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.model import LSTMAutoEncoder
from src.utils import create_sequences, load_channel, load_labels, scale_sequences


def train_one_epoch(model, optimizer, criterion, dataloader, device):
    model.train()
    total_loss = 0.0
    for (x,) in dataloader:
        x = x.to(device)
        optimizer.zero_grad()
        recon = model(x)
        loss = criterion(recon, x)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
    return total_loss / len(dataloader.dataset)


def main():
    parser = argparse.ArgumentParser(description="Train LSTM auto-encoder on NASA SMAP/MSL telemetry")
    parser.add_argument("--dataset", choices=["smap", "msl"], required=True, help="Spacecraft dataset")
    parser.add_argument("--channel", type=str, default=None, help="Specific channel ID (e.g. P-1). Omit to train on all channels.")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--seq_len", type=int, default=100)
    parser.add_argument("--step", type=int, default=5, help="Sliding window stride during training")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    labels_df = load_labels(args.data_dir, args.dataset)
    channels = [args.channel] if args.channel else labels_df["chan_id"].tolist()

    all_sequences = []
    for chan_id in channels:
        arr = load_channel(chan_id, split="train", data_dir=args.data_dir)
        seqs = create_sequences(arr, seq_len=args.seq_len, step=args.step)
        if len(seqs) > 0:
            all_sequences.append(seqs)

    if not all_sequences:
        raise RuntimeError("No training sequences were created. Check data_dir and channel names.")

    train_seqs = np.concatenate(all_sequences, axis=0)
    train_scaled, scaler = scale_sequences(train_seqs)

    train_tensor = torch.tensor(train_scaled, dtype=torch.float32)
    loader = DataLoader(TensorDataset(train_tensor), batch_size=args.batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = train_scaled.shape[2]
    model = LSTMAutoEncoder(input_dim=input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    print(f"Training on {args.dataset.upper()} ({len(channels)} channel(s), {len(train_seqs)} sequences) on {device}...")
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, optimizer, criterion, loader, device)
        print(f"Epoch {epoch}/{args.epochs} - Loss: {loss:.6f}")

    os.makedirs("models", exist_ok=True)
    suffix = args.channel if args.channel else "all"
    model_path = os.path.join("models", f"{args.dataset}_{suffix}_lstm.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "scaler": scaler,
            "seq_len": args.seq_len,
            "input_dim": input_dim,
            "dataset": args.dataset,
            "channel": args.channel,
        },
        model_path,
    )
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main()

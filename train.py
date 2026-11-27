import argparse
import os
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
from src.utils import load_telemetry, create_sequences, scale_data
from src.model import LSTMAutoEncoder

def train_one_epoch(model, optimizer, criterion, dataloader, device):
    model.train()
    total_loss = 0.0
    for batch in dataloader:
        x = batch[0].to(device)
        optimizer.zero_grad()
        recon = model(x)
        loss = criterion(recon, x)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
    return total_loss / len(dataloader.dataset)

def main():
    parser = argparse.ArgumentParser(description="Train LSTM auto‑encoder on spacecraft telemetry")
    parser.add_argument("--dataset", choices=["smap", "msl"], required=True, help="Dataset to train on")
    parser.add_argument("--seq_len", type=int, default=100, help="Sequence length")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    data_dir = os.path.join("data", args.dataset)
    # Assume all CSV files in the folder are series
    series_files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.csv')]
    all_data = []
    for f in series_files:
        arr = load_telemetry(f)
        all_data.append(arr)
    # Concatenate series for training (simple approach)
    data = np.concatenate(all_data, axis=0)
    sequences = create_sequences(data, seq_len=args.seq_len)
    # Scale
    train_scaled, scaler = scale_data(sequences)
    train_tensor = torch.tensor(train_scaled, dtype=torch.float32)
    dataset = TensorDataset(train_tensor)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LSTMAutoEncoder(input_dim=train_scaled.shape[2]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, optimizer, criterion, loader, device)
        print(f"Epoch {epoch}/{args.epochs} - Loss: {loss:.6f}")

    # Save model and scaler
    os.makedirs('models', exist_ok=True)
    model_path = os.path.join('models', f"{args.dataset}_lstm.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler': scaler,
        'seq_len': args.seq_len,
    }, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    main()

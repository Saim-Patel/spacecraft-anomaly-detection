import torch
import torch.nn as nn

class LSTMAutoEncoder(nn.Module):
    """Bidirectional LSTM auto‑encoder.
    It takes a sequence of shape (batch, seq_len, num_features) and tries to reconstruct the same sequence.
    The reconstruction error is used as an anomaly score.
    """
    def __init__(self, input_dim, hidden_dim=64, latent_dim=32, num_layers=2, dropout=0.2):
        super().__init__()
        self.encoder = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True,
        )
        # Project hidden state to latent space
        self.latent = nn.Linear(hidden_dim * 2, latent_dim)
        # Decoder reconstructs sequence from latent vector repeated
        self.decoder = nn.LSTM(
            latent_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True,
        )
        self.output_layer = nn.Linear(hidden_dim * 2, input_dim)

    def forward(self, x):
        # x: (B, T, D)
        enc_out, _ = self.encoder(x)  # (B, T, 2*H)
        # Take the last time step representation (mean over time)
        last_hidden = enc_out[:, -1, :]
        latent = self.latent(last_hidden)  # (B, latent_dim)
        # Expand latent to sequence length
        latent_seq = latent.unsqueeze(1).repeat(1, x.size(1), 1)  # (B, T, latent_dim)
        dec_out, _ = self.decoder(latent_seq)
        recon = self.output_layer(dec_out)  # (B, T, D)
        return recon

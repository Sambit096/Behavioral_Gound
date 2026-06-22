import torch
import torch.nn as nn


class EMAEncoder(nn.Module):
    """MLP encoder for daily objective EMA task scores."""

    def __init__(self, input_dim=6, d_ema=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, d_ema),
            nn.ReLU(),
            nn.Linear(d_ema, d_ema),
            nn.ReLU(),
        )

    def forward(self, x):
        """
        Args:
            x: (batch, num_days, num_features)

        Returns:
            (batch, d_ema) — mean-pooled over days
        """
        x = self.net(x)
        return x.mean(dim=1)

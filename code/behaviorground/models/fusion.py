import torch
import torch.nn as nn


class TwoTowerFusion(nn.Module):
    """Concatenates ACC and EMA encoder outputs."""

    def __init__(self):
        super().__init__()

    def forward(self, acc_out, ema_out):
        """
        Args:
            acc_out: (batch, d_model)
            ema_out: (batch, d_ema)

        Returns:
            (batch, d_model + d_ema)
        """
        return torch.cat([acc_out, ema_out], dim=-1)

import torch
import torch.nn as nn


class AccEncoder(nn.Module):
    """1D-CNN + Transformer encoder for raw tri-axial accelerometer data."""

    def __init__(self, input_dim=3, d_model=64, nhead=4, num_layers=4):
        super().__init__()

        self.conv1 = nn.Conv1d(input_dim, d_model, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(d_model)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, batch_first=True,
            dim_feedforward=d_model * 4, dropout=0.1,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x, pad_mask=None):
        """
        Args:
            x: (batch, seq_len, input_dim)
            pad_mask: (batch, seq_len) — 1.0 for real, 0.0 for padded

        Returns:
            (batch, d_model) — pooled representation
        """
        x = x.permute(0, 2, 1)  # (batch, channels, seq_len)
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = x.permute(0, 2, 1)  # (batch, seq_len, d_model)

        src_key_padding_mask = None
        if pad_mask is not None:
            src_key_padding_mask = pad_mask == 0.0

        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)

        if pad_mask is not None:
            mask_expanded = pad_mask.unsqueeze(-1)
            x = (x * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
        else:
            x = x.mean(dim=1)

        return x

"""CNN-BiLSTM architecture used for bilateral vGRF estimation."""

from __future__ import annotations

import torch
from torch import nn


class CNN_BiLSTM(nn.Module):
    """Sequence-to-sequence regressor with configurable IMU input channels."""

    def __init__(
        self,
        input_channels: int = 78,
        conv1_out_channels: int = 256,
        conv2_out_channels: int = 128,
        lstm_hidden_size: int = 256,
        lstm_layers: int = 3,
        dropout_rate: float = 0.1,
        output_dim: int = 2,
        kernel_size: int = 3,
        fc1_size: int = 60,
        fc2_size: int = 30,
    ) -> None:
        super().__init__()
        if input_channels <= 0 or output_dim <= 0:
            raise ValueError("input_channels and output_dim must be positive")

        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(input_channels, conv1_out_channels, kernel_size, padding=padding)
        self.conv2 = nn.Conv1d(conv1_out_channels, conv2_out_channels, kernel_size, padding=padding)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.lstm = nn.LSTM(
            input_size=conv2_out_channels,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_rate if lstm_layers > 1 else 0.0,
        )
        self.fc1 = nn.Linear(lstm_hidden_size * 2, fc1_size)
        self.bn_fc1 = nn.BatchNorm1d(fc1_size)
        self.fc2 = nn.Linear(fc1_size, fc2_size)
        self.bn_fc2 = nn.BatchNorm1d(fc2_size)
        self.fc3 = nn.Linear(fc2_size, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(batch, time, channels)`` to ``(batch, time, output_dim)``."""
        if x.ndim != 3:
            raise ValueError(f"Expected a 3D tensor, received shape {tuple(x.shape)}")

        x = x.permute(0, 2, 1)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.dropout(x)
        x = x.permute(0, 2, 1)
        x, _ = self.lstm(x)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.bn_fc1(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.bn_fc2(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = self.relu(x)
        return self.fc3(x)

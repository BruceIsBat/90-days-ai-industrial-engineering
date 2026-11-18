"""
01-predictive-maintenance/src/models/cnn_model.py
PyTorch 1D-CNN model for Remaining Useful Life (RUL) estimation on C-MAPSS FD001.
"""

import torch
import torch.nn as nn


class CMAPSSCNN(nn.Module):
    def __init__(
        self,
        input_dim: int = 14,
        hidden_dim: int = 64,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_dim = input_dim

        self.features = nn.Sequential(
            nn.Conv1d(input_dim, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )

        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.features(x)
        x = x.squeeze(-1)
        out = self.regressor(x)
        return out.squeeze(-1)

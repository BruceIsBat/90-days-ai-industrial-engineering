"""
01-predictive-maintenance/src/models/lstm_model.py
PyTorch LSTM model for Remaining Useful Life (RUL) estimation on C-MAPSS FD001.
"""

import torch
import torch.nn as nn


class CMAPSSLSTM(nn.Module):
    """
    Standard multi-layer LSTM for RUL regression.
    Because the sequence dataset left-pads short trajectories, the final observed 
    cycle is always guaranteed to be at index -1 of the sequence dimension.
    """
    def __init__(
        self,
        input_dim: int = 14,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, input_dim)
            mask: BoolTensor of shape (batch_size, seq_len) (optional)
        Returns:
            Tensor of shape (batch_size,) representing predicted RUL
        """
        # lstm_out shape: (batch_size, seq_len, hidden_dim)
        lstm_out, _ = self.lstm(x)

        # Because of left-padding, the final valid timestep is always at the end
        last_timestep = lstm_out[:, -1, :]

        # Regression head -> shape (batch_size, 1) -> squeezed to (batch_size,)
        out = self.regressor(last_timestep).squeeze(-1)
        return out
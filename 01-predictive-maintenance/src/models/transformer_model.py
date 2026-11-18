"""
01-predictive-maintenance/src/models/transformer_model.py
PyTorch Transformer encoder for Remaining Useful Life (RUL) estimation on C-MAPSS FD001.
"""

import torch
import torch.nn as nn


class CMAPSSTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int = 14,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        dim_feedforward: int = 128,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.input_proj = nn.Linear(input_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.regressor = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(-1)
        x = x + positions / max(seq_len, 1)
        x = self.transformer(x)
        out = self.regressor(x[:, -1, :])
        return out.squeeze(-1)

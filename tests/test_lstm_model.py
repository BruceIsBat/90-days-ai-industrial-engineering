"""
tests/test_lstm_model.py
Verifies forward pass shapes and behavior of CMAPSSLSTM.
"""

import pytest
import torch
from src.models.lstm_model import CMAPSSLSTM


def test_lstm_forward_shape():
    batch_size = 16
    seq_len = 30
    num_sensors = 14

    model = CMAPSSLSTM(input_dim=num_sensors, hidden_dim=64, num_layers=2)
    x = torch.randn(batch_size, seq_len, num_sensors)
    out = model(x)

    # Must output a 1D tensor of length batch_size to prevent metrics broadcasting bugs
    assert out.shape == (batch_size,)
    assert not torch.isnan(out).any()


def test_lstm_single_sequence_batch():
    # Ensures batch_size=1 works without squeeze() destroying the batch dimension
    model = CMAPSSLSTM(input_dim=14, hidden_dim=32, num_layers=1)
    x = torch.randn(1, 30, 14)
    out = model(x)
    
    assert out.shape == (1,)
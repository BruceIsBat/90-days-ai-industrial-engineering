"""
experiments/diagnostics/overfit.py
Tests whether the LSTM can overfit a 32-sample batch.
Computes true mean/STD of training labels and compares model MSE to batch variance.
"""
import sys
from pathlib import Path
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.optim as optim

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "01-predictive-maintenance"))

from src.models.lstm_model import CMAPSSLSTM
from src.data.cmapss_loader import load_cmapss_subset

def run_overfit_and_stats():
    print("\n=== BLOCK 1: Capped Training Label Stats ===")
    data_dir = REPO_ROOT / "data/raw/cmapss"
    
    try:
        train_df, _, _ = load_cmapss_subset(subset="FD001", data_dir=data_dir, max_rul=125.0)
        if isinstance(train_df, pl.DataFrame):
            y_train = train_df["rul"].to_numpy()
        else:
            y_train = np.array(train_df).flatten()
            
        label_mean = np.mean(y_train)
        label_std = np.std(y_train)
        
        print(f"Label Mean: {label_mean:.4f}")
        print(f"Label STD:  {label_std:.4f}")
        print(f"(Expected RMSE floor if model acts as a constant mean-predictor: ~{label_std:.4f})")
    except Exception as e:
        print(f"Could not load data for stats: {e}")

    print("\n=== BLOCK 2: Overfit-32 Test ===")
    
    torch.manual_seed(42)
    model = CMAPSSLSTM(input_dim=14, hidden_dim=64, num_layers=2)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    # Dummy Batch (32 samples, seq_len 30, 14 features)
    x = torch.randn(32, 30, 14)
    y = torch.rand(32) * 125.0
    
    batch_variance = y.var(unbiased=False).item()
    print(f"Dummy Batch Target Variance: {batch_variance:.4f}\n")

    for i in range(2001):
        optimizer.zero_grad()
        preds = model(x)
        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()
        
        if i == 0:
            print(f"Step {i:04d} | MSE: {loss.item():>9.4f} | Output STD: {preds.std().item():.4f}")
        elif i in [50, 100, 500, 1000]:
            print(f"Step {i:04d} | MSE: {loss.item():>9.4f}")
        elif i == 2000:
            print(f"Step 2000 | MSE: {loss.item():>9.4f} | Output STD: {preds.std().item():.4f} | Batch Var: {batch_variance:.4f}")

if __name__ == "__main__":
    run_overfit_and_stats()
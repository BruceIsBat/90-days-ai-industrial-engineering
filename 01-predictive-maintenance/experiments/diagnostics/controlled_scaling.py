"""
experiments/diagnostics/controlled_scaling.py
Executes the split mean identification and the controlled scaling overfit test.
"""


import sys
from pathlib import Path
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "01-predictive-maintenance"))

from src.data.cmapss_loader import load_cmapss_subset
from src.data.sequence_dataset import prepare_sequence_datasets
from src.models.lstm_model import CMAPSSLSTM
from common.splits import split_trajectories_by_unit

def run_diagnostics():
    # --- TASK 1: Find 79.9896 ---
    print("=== TASK 1: Identifying 79.9896 ===")
    data_dir = REPO_ROOT / "data/raw/cmapss"
    train_df, test_df, test_truth = load_cmapss_subset(data_dir=data_dir, subset="FD001", max_rul=125.0)
    
    # 1. Test labels mean
    if isinstance(test_truth, pl.DataFrame):
        y_test_raw = test_truth["rul"].to_numpy()
    else:
        y_test_raw = np.array(test_truth).flatten()
    y_test_capped = np.minimum(y_test_raw, 125.0)
    
    # 2. Sequence dataset mean
    unique_train_units = train_df["unit_number"].unique().sort().to_numpy()
    train_units, val_units = split_trajectories_by_unit(unique_train_units, 0.2, 42)
    train_ds, _, _, _ = prepare_sequence_datasets(
        train_df, test_df, y_test_capped, train_units, val_units, window_size=30
    )
    
    # 3. Model output bias
    try:
        preds = np.load(REPO_ROOT / "01-predictive-maintenance/predictions/lstm_fd001_seed_42.npy")
        pred_mean = preds.mean()
    except FileNotFoundError:
        pred_mean = "File not found"

    print(f"Mean of capped test labels:                 {y_test_capped.mean():.4f}")
    print(f"Mean of sequence dataset train windows:     {train_ds.targets.mean().item():.4f}")
    print(f"Mean of LSTM seed 42 predictions:           {pred_mean}")

    # --- TASK 2: Controlled Scaling Overfit ---
    print("\n=== TASK 2: Unscaled vs Scaled (Same Batch) ===")
    
    torch.manual_seed(42)
    x_batch = torch.randn(32, 30, 14)
    y_batch = torch.rand(32) * 125.0
    y_scaled = y_batch / 125.0
    
    var_unscaled = y_batch.var(unbiased=False).item()
    var_scaled = y_scaled.var(unbiased=False).item()
    
    print(f"Unscaled Batch Var: {var_unscaled:.4f} | Target 10%: {var_unscaled * 0.1:.4f}")
    print(f"Scaled Batch Var:   {var_scaled:.4f} | Target 10%: {var_scaled * 0.1:.4f}\n")
    
    # Unscaled Run
    torch.manual_seed(42)
    model_u = CMAPSSLSTM(input_dim=14, hidden_dim=64, num_layers=2)
    opt_u = optim.Adam(model_u.parameters(), lr=1e-3)
    crit = nn.MSELoss()
    
    step_u = None
    for i in range(2001):
        opt_u.zero_grad()
        loss = crit(model_u(x_batch), y_batch)
        loss.backward()
        opt_u.step()
        if step_u is None and loss.item() < (var_unscaled * 0.1):
            step_u = i
            
    # Scaled Run
    torch.manual_seed(42)
    model_s = CMAPSSLSTM(input_dim=14, hidden_dim=64, num_layers=2)
    opt_s = optim.Adam(model_s.parameters(), lr=1e-3)
    
    step_s = None
    for i in range(2001):
        opt_s.zero_grad()
        loss = crit(model_s(x_batch), y_scaled)
        loss.backward()
        opt_s.step()
        if step_s is None and loss.item() < (var_scaled * 0.1):
            step_s = i

    print(f"Unscaled run reached <10% variance at step: {step_u}")
    print(f"Scaled run reached <10% variance at step:   {step_s}")


def check_bias():
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    data_dir = REPO_ROOT / "data/raw/cmapss"
    train_df, test_df, test_truth = load_cmapss_subset(subset="FD001", data_dir=data_dir, max_rul=125.0)
    
    raw_test_rul = test_truth["rul"].to_numpy() if isinstance(test_truth, pl.DataFrame) else np.array(test_truth).flatten()
        
    unique_train_units = train_df["unit_number"].unique().sort().to_numpy()
    train_units, val_units = split_trajectories_by_unit(unique_train_units, val_ratio=0.2, seed=seed)
    
    train_ds, val_ds, _, _ = prepare_sequence_datasets(
        train_df=train_df, test_df=test_df, raw_test_rul=raw_test_rul,
        train_units=train_units, val_units=val_units, window_size=30, max_rul=125.0
    )
    
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    
    model = CMAPSSLSTM(input_dim=14, hidden_dim=64, num_layers=2)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    # Train exactly 26 epochs (0 through 25) to match the early-stopping point
    print("Training to Epoch 25 to recover checkpoint state...")
    for epoch in range(26):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(batch["x"]), batch["y"])
            loss.backward()
            optimizer.step()
            
    # Extract the bias from the final Linear(32, 1) layer
    bias = model.regressor[-1].bias.item()
    print(f"Final Regressor Bias at Epoch 25: {bias:.4f}")
    

if __name__ == "__main__":
    run_diagnostics()
    check_bias()
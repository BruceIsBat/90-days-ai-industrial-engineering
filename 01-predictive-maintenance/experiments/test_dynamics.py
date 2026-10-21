"""
experiments/test_dynamics.py
Executes the reviewer's 3 tasks: 
1. Reproduces the 79.9896 mean from the split arrays.
2. Prints the per-feature STD of a training batch.
3. Runs the target-scale overfit experiment.
"""
import sys
from pathlib import Path
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "01-predictive-maintenance"))

from src.models.lstm_model import CMAPSSLSTM
from src.data.cmapss_loader import load_cmapss_subset
from src.data.sequence_dataset import prepare_sequence_datasets
from common.splits import split_trajectories_by_unit

def run_diagnostics():
    torch.manual_seed(42)
    np.random.seed(42)
    
    # --- TASK 1: Reproduce the 79.9896 Mean ---
    print("=== TASK 1: Split Mean Verification ===")
    data_dir = REPO_ROOT / "data/raw/cmapss"
    train_df, test_df, test_truth = load_cmapss_subset(data_dir=data_dir, subset="FD001", max_rul=125.0)
    
    unique_train_units = train_df["unit_number"].unique().sort().to_numpy()
    train_units, val_units = split_trajectories_by_unit(unique_train_units, 0.2, 42)
    
    y_global = train_df["rul"].to_numpy()
    y_train_split = train_df.filter(pl.col("unit_number").is_in(train_units))["rul"].to_numpy()
    y_val_split = train_df.filter(pl.col("unit_number").is_in(val_units))["rul"].to_numpy()
    
    print(f"Global Train Mean: {y_global.mean():.4f}")
    print(f"80% Train Split Mean: {y_train_split.mean():.4f}")
    print(f"20% Val Split Mean:   {y_val_split.mean():.4f}\n")

    # --- TASK 2: Per-Feature STD of a Training Batch ---
    print("=== TASK 2: Dataloader Signal Check ===")
    raw_test_rul = test_truth["rul"].to_numpy() if isinstance(test_truth, pl.DataFrame) else np.array(test_truth).flatten()
    
    train_ds, _, _, scaler = prepare_sequence_datasets(
        train_df, test_df, raw_test_rul, train_units, val_units, window_size=30
    )
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    
    batch = next(iter(train_loader))
    x_batch = batch["x"]  # Shape: (32, 30, 14)
    y_batch = batch["y"]
    
    # Calculate STD across the batch and sequence dimensions for each of the 14 features
    feature_stds = x_batch.std(dim=(0, 1)).numpy()
    print("Per-feature STD of one training batch (x):")
    print(np.round(feature_stds, 4))
    if (feature_stds == 0).any():
        print("WARNING: Flat features detected in the dataloader!\n")

    # --- TASK 3: Target-Scale Overfit Experiment ---
    print("=== TASK 3: Target-Scale Overfit (y_scaled = y / 125.0) ===")
    print("PREDICTION: Scaling targets to [0, 1] will eliminate the initial 3000+ MSE gradient shock. The LSTM gates will not saturate, and MSE will rapidly drop smoothly below 0.01 within a fraction of the steps, proving unscaled targets caused the mean-predictor plateau.\n")
    
    model = CMAPSSLSTM(input_dim=14, hidden_dim=64, num_layers=2)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    # Scale the targets strictly to [0, 1]
    y_batch_scaled = y_batch / 125.0
    batch_var_scaled = y_batch_scaled.var(unbiased=False).item()
    print(f"Scaled Batch Target Variance: {batch_var_scaled:.6f}\n")

    for i in range(501):
        optimizer.zero_grad()
        preds = model(x_batch)
        loss = criterion(preds, y_batch_scaled)
        loss.backward()
        optimizer.step()
        
        if i == 0:
            print(f"Step {i:03d} | MSE: {loss.item():>7.6f} | Output STD: {preds.std().item():.4f}")
        elif i in [50, 100, 250]:
            print(f"Step {i:03d} | MSE: {loss.item():>7.6f}")
        elif i == 500:
            print(f"Step 500 | MSE: {loss.item():>7.6f} | Output STD: {preds.std().item():.4f} | Batch Var: {batch_var_scaled:.6f}")

if __name__ == "__main__":
    run_diagnostics()
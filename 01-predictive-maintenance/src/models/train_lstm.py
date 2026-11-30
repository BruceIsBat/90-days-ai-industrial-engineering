"""
01-predictive-maintenance/src/models/train_lstm.py
Training loop for the LSTM model on C-MAPSS FD001.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "01-predictive-maintenance"))

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import root_mean_squared_error

from src.data.cmapss_loader import load_cmapss_subset
from src.data.sequence_dataset import prepare_sequence_datasets
from src.models.lstm_model import CMAPSSLSTM
from common.splits import split_trajectories_by_unit
from common.metrics import compute_nasa_score
from common.run_logger import log_experiment


def train_evaluate_lstm(seed: int, epochs: int, batch_size: int, lr: float, window_size: int):
    # 1. Reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. Load Data
    data_dir = REPO_ROOT / "data/raw/cmapss"
    train_df, test_df, test_truth_df = load_cmapss_subset(
        subset="FD001", data_dir=data_dir, max_rul=125.0
    )    

    if isinstance(test_truth_df, pl.DataFrame):
        raw_test_rul = test_truth_df["rul"].to_numpy()
    else:
        raw_test_rul = np.array(test_truth_df).flatten()
    
    unique_train_units = train_df["unit_number"].unique().sort().to_numpy()
    train_units, val_units = split_trajectories_by_unit(
        unique_train_units, val_ratio=0.2, seed=seed
    )

    # 3. Build Datasets & Loaders
    train_ds, val_ds, test_ds, scaler = prepare_sequence_datasets(
        train_df=train_df,
        test_df=test_df,
        raw_test_rul=raw_test_rul,
        train_units=train_units,
        val_units=val_units,
        window_size=window_size,
        max_rul=125.0
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # 4. Initialize Model
    model = CMAPSSLSTM(input_dim=len(scaler.feature_cols), hidden_dim=64, num_layers=2).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # 5. Training Loop with Early Stopping
    best_val_loss = float('inf')
    patience = 20
    patience_counter = 0

    print(f"--- Training LSTM (Seed {seed}) on {device} ---")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)

            y_scale = y/125.0  # Scale target to [0, 1] for training

            optimizer.zero_grad()
            preds = model(x)
            loss = criterion(preds, y_scale)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)
            
        train_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                x = batch["x"].to(device)
                y = batch["y"].to(device)
                y_scale = y/125.0  # Scale target to [0, 1] for validation
                preds = model(x)
                val_loss += criterion(preds, y_scale).item() * x.size(0)
        val_loss /= len(val_loader.dataset)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if epoch % 10 == 0 or patience_counter >= patience:
            print(f"Epoch {epoch:03d} | Train MSE: {train_loss:.4f} | Val MSE: {val_loss:.4f}")
            
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch}. Best Val MSE: {best_val_loss:.4f}")
            break

    # 6. Test Evaluation
    model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})
    model.eval()
    test_preds = []
    test_targets = []

    with torch.no_grad():
        for batch in test_loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            preds = model(x)

            preds_unscaled = preds * 125.0  # Unscale predictions back to original RUL range
            test_preds.extend(preds_unscaled.cpu().numpy())
            test_targets.extend(y.cpu().numpy())

    test_preds = np.array(test_preds)
    test_targets = np.array(test_targets)

    # 7. Metrics & Logging
    capped_rmse = root_mean_squared_error(test_targets, test_preds)
    nasa_score = compute_nasa_score(test_targets, test_preds)

    print(f"\n[Seed {seed}] Test Capped RMSE: {capped_rmse:.4f}")
    print(f"[Seed {seed}] Test NASA Score:  {nasa_score:.4f}")

    # Save predictions
    preds_dir = REPO_ROOT / "01-predictive-maintenance/predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)
    np.save(preds_dir / f"lstm_fd001_seed_{seed}.npy", test_preds)

    config_payload = {
        "window_size": window_size, "batch_size": batch_size,
        "lr": lr, "hidden_dim": 64, "num_layers": 2, "early_stopping": patience
    }

    log_experiment(
        project="01-predictive-maintenance",
        phase="Phase 1",
        model_name="lstm_baseline",
        dataset="C-MAPSS_FD001",
        split="test",
        seed=seed,
        metric_name="RMSE",
        metric_value=capped_rmse,
        device=str(device),
        config=config_payload,
        notes="Primary capped metric; PyTorch LSTM"
    )

    log_experiment(
        project="01-predictive-maintenance",
        phase="Phase 1",
        model_name="lstm_baseline",
        dataset="C-MAPSS_FD001",
        split="test",
        seed=seed,
        metric_name="NASA_Score",
        metric_value=nasa_score,
        device=str(device),
        config=config_payload,
        notes="NASA PHM08 asymmetric score; capped RUL target",
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--window_size", type=int, default=30)
    args = parser.parse_args()

    train_evaluate_lstm(args.seed, args.epochs, args.batch_size, args.lr, args.window_size)
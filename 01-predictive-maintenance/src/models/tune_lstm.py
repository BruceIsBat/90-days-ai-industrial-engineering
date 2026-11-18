"""
01-predictive-maintenance/src/models/tune_lstm.py
Optuna hyperparameter tuning for the PyTorch LSTM model on C-MAPSS FD001.
"""

import argparse
import sys
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "01-predictive-maintenance"))

import numpy as np
import polars as pl
import optuna
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.data.cmapss_loader import load_cmapss_subset
from src.data.sequence_dataset import prepare_sequence_datasets
from src.models.lstm_model import CMAPSSLSTM
from common.splits import split_trajectories_by_unit

def objective(trial):
    # 1. Hyperparameter Search Space
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    hidden_dim = trial.suggest_categorical("hidden_dim", [32, 64, 128])
    num_layers = trial.suggest_int("num_layers", 1, 3)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    batch_size = trial.suggest_categorical("batch_size", [128, 256, 512])
    window_size = 30
    seed = 42
    epochs = 100
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. Data Loading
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

    train_ds, val_ds, _, scaler = prepare_sequence_datasets(
        train_df=train_df, test_df=test_df, raw_test_rul=raw_test_rul,
        train_units=train_units, val_units=val_units, window_size=window_size
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # 3. Model Initialization
    model = CMAPSSLSTM(
        input_dim=len(scaler.feature_cols), 
        hidden_dim=hidden_dim, 
        num_layers=num_layers,
        dropout=dropout
    ).to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # 4. Training Loop with Early Stopping
    best_val_loss = float('inf')
    patience = 15
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                x = batch["x"].to(device)
                y = batch["y"].to(device)
                val_loss += criterion(model(x), y).item() * x.size(0)
        val_loss /= len(val_loader.dataset)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break
            
        # Pruning unpromising trials
        trial.report(best_val_loss, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    # Optuna optimizes for minimum validation MSE
    return best_val_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=50)
    args = parser.parse_args()

    print(f"Starting Optuna hyperparameter optimization ({args.trials} trials)...")
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=args.trials)

    print("\nBest Trial:")
    print(f"  Val MSE: {study.best_trial.value:.4f}")
    print("  Hyperparameters: ")
    for key, value in study.best_trial.params.items():
        print(f"    {key}: {value}")
        
    # Save the best parameters to disk
    out_dir = REPO_ROOT / "01-predictive-maintenance/configs"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "best_lstm_params.json", "w") as f:
        json.dump(study.best_trial.params, f, indent=4)
    print(f"\nBest hyperparameters saved to {out_dir / 'best_lstm_params.json'}")
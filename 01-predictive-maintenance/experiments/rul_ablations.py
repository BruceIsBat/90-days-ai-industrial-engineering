"""C-MAPSS RUL ablations over sequence window length and feature-set size."""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = REPO_ROOT / "01-predictive-maintenance"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from common.metrics import compute_rmse
from common.run_logger import log_experiment
from common.splits import split_trajectories_by_unit
from src.data.cmapss_loader import load_cmapss_subset
from src.data.sequence_dataset import prepare_sequence_datasets
from src.models.lstm_model import CMAPSSLSTM


def run(seed: int, window_size: int, feature_count: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    data_dir = REPO_ROOT / "data" / "raw" / "cmapss"
    train_df, test_df, raw_truth = load_cmapss_subset(data_dir, subset="FD001", max_rul=125.0)
    units = train_df["unit_number"].unique().sort().to_numpy()
    train_units, val_units = split_trajectories_by_unit(units, val_ratio=0.2, seed=seed)

    original_feature_cols = [c for c in train_df.columns if c.startswith("sensor_")]
    retained = original_feature_cols[:feature_count]
    if feature_count < len(original_feature_cols):
        train_df = train_df.select(["unit_number", "time_cycles", "rul"] + retained)
        test_df = test_df.select(["unit_number", "time_cycles"] + retained)

    train_ds, val_ds, test_ds, scaler = prepare_sequence_datasets(
        train_df, test_df, np.asarray(raw_truth), train_units, val_units,
        window_size=window_size, max_rul=125.0,
    )
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CMAPSSLSTM(input_dim=len(scaler.feature_cols), hidden_dim=64, num_layers=1).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    for _ in range(40):
        model.train()
        for batch in train_loader:
            x, y = batch["x"].to(device), batch["y"].to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y / 125.0)
            loss.backward()
            optimizer.step()

    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            x, y = batch["x"].to(device), batch["y"].to(device)
            predictions.extend((model(x).cpu().numpy() * 125.0).tolist())
            targets.extend(y.cpu().numpy().tolist())
    rmse = compute_rmse(np.asarray(targets), np.asarray(predictions))
    return rmse


def main():
    for window_size in (15, 30, 45):
        rmse = run(42, window_size, 14)
        print(f"window={window_size}: RMSE={rmse:.4f}")
        log_experiment(project="01-predictive-maintenance", phase="Phase 2", model_name="lstm_window_ablation",
                       dataset="C-MAPSS_FD001", split="test", seed=42, metric_name="RMSE",
                       metric_value=rmse, device="cpu", config={"window_size": window_size},
                       notes="C-MAPSS window-length ablation")

    for feature_count in (7, 14):
        rmse = run(42, 30, feature_count)
        print(f"feature_count={feature_count}: RMSE={rmse:.4f}")
        log_experiment(project="01-predictive-maintenance", phase="Phase 2", model_name="lstm_feature_ablation",
                       dataset="C-MAPSS_FD001", split="test", seed=42, metric_name="RMSE",
                       metric_value=rmse, device="cpu", config={"window_size": 30, "feature_count": feature_count},
                       notes="C-MAPSS feature-set ablation")


if __name__ == "__main__":
    main()

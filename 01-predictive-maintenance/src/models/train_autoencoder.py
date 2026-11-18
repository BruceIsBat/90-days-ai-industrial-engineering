"""C-MAPSS FD001 reconstruction autoencoder for anomaly monitoring."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ROOT = REPO_ROOT / "01-predictive-maintenance"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from common.run_logger import log_experiment
from common.seeds import set_seed
from common.splits import split_trajectories_by_unit
from src.data.cmapss_loader import load_cmapss_subset
from src.data.features import INFORMATIVE_SENSORS


class CMAPSSAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def terminal_rows(df, units):
    return df.filter(df["unit_number"].is_in(units)).group_by("unit_number").last().sort("unit_number")


def main(seed: int, epochs: int, batch_size: int, lr: float):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = REPO_ROOT / "data" / "raw" / "cmapss"
    train_df, test_df, raw_truth = load_cmapss_subset(data_dir, subset="FD001", max_rul=125.0)

    unique_units = train_df["unit_number"].unique().sort().to_numpy()
    train_units, val_units = split_trajectories_by_unit(unique_units, val_ratio=0.2, seed=seed)
    train_rows = terminal_rows(train_df, train_units)
    val_rows = terminal_rows(train_df, val_units)

    features = [c for c in INFORMATIVE_SENSORS if c in train_df.columns]
    train_values = train_rows.select(features).to_numpy().astype(np.float32)
    val_values = val_rows.select(features).to_numpy().astype(np.float32)
    test_values = terminal_rows(test_df, test_df["unit_number"].unique().sort().to_numpy()).select(features).to_numpy().astype(np.float32)

    minimum = train_values.min(axis=0)
    span = np.where((train_values.max(axis=0) - minimum) == 0, 1.0, train_values.max(axis=0) - minimum)
    train_scaled = (train_values - minimum) / span
    val_scaled = (val_values - minimum) / span
    test_scaled = (test_values - minimum) / span

    train_tensor = torch.from_numpy(train_scaled).to(device)
    val_tensor = torch.from_numpy(val_scaled).to(device)
    train_loader = DataLoader(TensorDataset(train_tensor), batch_size=batch_size, shuffle=True)

    model = CMAPSSAutoencoder(len(features), hidden_dim=32).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    best_loss = float("inf")
    best_state = None

    for _ in range(epochs):
        model.train()
        for (batch,) in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(batch), batch)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(val_tensor), val_tensor).item()
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_reconstruction = model(val_tensor).cpu().numpy()
        test_reconstruction = model(torch.from_numpy(test_scaled).to(device)).cpu().numpy()

    val_error = np.mean((val_reconstruction - val_scaled) ** 2, axis=1)
    test_error = np.mean((test_reconstruction - test_scaled) ** 2, axis=1)
    threshold = float(np.quantile(val_error, 0.95))
    alarms = test_error > threshold

    np.save(PROJECT_ROOT / "predictions" / "autoencoder_fd001_reconstruction_error.npy", test_error)
    np.save(PROJECT_ROOT / "predictions" / "autoencoder_fd001_alarm.npy", alarms)

    truth = np.minimum(np.asarray(raw_truth, dtype=np.float64), 125.0)
    from scipy.stats import spearmanr
    rho = float(spearmanr(truth, test_error).statistic)

    print(f"Validation reconstruction MSE: {best_loss:.6f}")
    print(f"95th-percentile alarm threshold: {threshold:.6f}")
    print(f"Test engines flagged: {alarms.sum()} / {len(alarms)}")
    print(f"Spearman correlation(test RUL, reconstruction error): {rho:.4f}")

    log_experiment(
        project="01-predictive-maintenance", phase="Phase 2", model_name="cmapss_autoencoder",
        dataset="C-MAPSS_FD001", split="test", seed=seed, metric_name="alarm_rate",
        metric_value=float(alarms.mean()), device=str(device),
        config={"threshold_quantile": 0.95, "threshold": threshold, "features": len(features), "epochs": epochs},
        notes="Terminal-window reconstruction anomaly monitor; threshold fitted only on validation engines",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    main(args.seed, args.epochs, args.batch_size, args.lr)

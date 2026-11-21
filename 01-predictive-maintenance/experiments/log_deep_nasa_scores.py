"""Reconcile NASA asymmetric scores for existing five-seed C-MAPSS predictions."""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = REPO_ROOT / "01-predictive-maintenance"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from common.metrics import compute_nasa_score, compute_rmse
from common.run_logger import log_experiment
from src.data.cmapss_loader import load_cmapss_subset


def main():
    data_dir = REPO_ROOT / "data" / "raw" / "cmapss"
    pred_dir = PROJECT_ROOT / "predictions"
    _, _, raw_truth = load_cmapss_subset(data_dir, subset="FD001", max_rul=125.0)
    y_true = np.minimum(np.asarray(raw_truth, dtype=np.float64).reshape(-1), 125.0)

    for model_name in ("lstm", "cnn", "transformer"):
        seed_scores = []
        for seed in (42, 43, 44, 45, 46):
            path = pred_dir / f"{model_name}_fd001_seed_{seed}.npy"
            if not path.exists():
                raise FileNotFoundError(f"Missing prediction artifact: {path}")
            y_pred = np.asarray(np.load(path), dtype=np.float64).reshape(-1)
            if y_pred.shape != y_true.shape:
                raise ValueError(f"Shape mismatch for {path}: {y_pred.shape} != {y_true.shape}")

            rmse = compute_rmse(y_true, y_pred)
            nasa = compute_nasa_score(y_true, y_pred)
            seed_scores.append(nasa)
            log_experiment(
                project="01-predictive-maintenance",
                phase="Phase 2",
                model_name=f"{model_name}_baseline",
                dataset="C-MAPSS_FD001",
                split="test",
                seed=seed,
                metric_name="NASA_Score",
                metric_value=nasa,
                device="cpu",
                config={"capped_target": True, "rmse": rmse, "max_rul": 125.0},
                notes="NASA PHM08 score reconciled from saved five-seed prediction artifact",
            )

        print(f"{model_name}: seeds 42-46 NASA mean={float(np.mean(seed_scores)):.4f}")


if __name__ == "__main__":
    main()

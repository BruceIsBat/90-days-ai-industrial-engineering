"""Linear C-MAPSS baselines for Phase 1 parity evidence."""

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = REPO_ROOT / "01-predictive-maintenance"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from common.metrics import compute_nasa_score, compute_rmse
from common.run_logger import log_experiment
from src.models.tabular_baseline import prepare_tabular_splits


def main():
    data_dir = REPO_ROOT / "data" / "raw" / "cmapss"
    (X_train, y_train), (X_val, y_val), (X_test, y_test_capped, y_test_uncapped), feature_names = prepare_tabular_splits(
        data_dir, subset="FD001", split_seed=42
    )

    for name, model in (
        ("linear_regression", LinearRegression()),
        ("ridge_regression", Ridge(alpha=1.0)),
    ):
        model.fit(X_train, y_train)
        train_val = np.concatenate([X_train, X_val])
        train_val_y = np.concatenate([y_train, y_val])
        model.fit(train_val, train_val_y)
        pred = np.clip(model.predict(X_test), 0.0, 125.0)
        rmse = compute_rmse(y_test_capped, pred)
        nasa = compute_nasa_score(y_test_capped, pred)
        print(f"{name}: RMSE={rmse:.4f}, NASA={nasa:.2f}")

        for metric_name, metric_value in (("RMSE", rmse), ("NASA_Score", nasa)):
            log_experiment(
                project="01-predictive-maintenance", phase="Phase 1", model_name=name,
                dataset="C-MAPSS_FD001", split="test", seed=42,
                metric_name=metric_name, metric_value=metric_value, device="cpu",
                config={"n_features": len(feature_names), "split_seed": 42},
                notes="Phase 1 linear C-MAPSS baseline",
            )


if __name__ == "__main__":
    main()

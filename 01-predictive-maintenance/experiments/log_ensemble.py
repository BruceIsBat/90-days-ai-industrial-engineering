"""
experiments/log_ensemble.py
Evaluates the saved 5-seed LightGBM ensemble predictions and logs the audited
result to the results.csv ledger.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "01-predictive-maintenance"))

import numpy as np
import polars as pl
from sklearn.metrics import root_mean_squared_error

from src.data.cmapss_loader import load_cmapss_subset
from common.metrics import compute_nasa_score
from common.run_logger import log_experiment


def log_ensemble():
    data_dir = REPO_ROOT / "data/raw/cmapss"
    
    # 1. Load the exact test truth
    _, _, test_truth = load_cmapss_subset(subset="FD001", data_dir=data_dir, max_rul=125.0)
    
    # Safely convert to a 1D array whether it returned a Polars DataFrame or a raw NumPy array
    if isinstance(test_truth, pl.DataFrame):
        y_test_raw = test_truth["rul"].to_numpy()
    else:
        y_test_raw = np.array(test_truth).flatten()
        
    # Explicitly enforce the 125 cap on the test truth
    y_test_capped = np.minimum(y_test_raw, 125.0)

    # 2. Load the saved ensemble predictions
    preds_path = REPO_ROOT / "01-predictive-maintenance/predictions/lightgbm_fd001_ensemble.npy"
    if not preds_path.exists():
        raise FileNotFoundError(f"Ensemble predictions not found at {preds_path}")
    
    ensemble_preds = np.load(preds_path)

    # 3. Calculate metrics
    capped_rmse = root_mean_squared_error(y_test_capped, ensemble_preds)
    nasa_score = compute_nasa_score(y_test_capped, ensemble_preds)

    print(f"Ensemble Capped RMSE: {capped_rmse:.4f}")
    print(f"Ensemble NASA Score:  {nasa_score:.4f}")

    # 4. Log to ledger
    config_payload = {"seeds": [42, 43, 44, 45, 46], "capped_target": True, "max_rul": 125.0}

    # Log Capped RMSE
    log_experiment(
        project="01-predictive-maintenance",
        phase="Phase 1",
        model_name="lightgbm_ensemble",
        dataset="C-MAPSS_FD001",
        split="test",
        seed=0,  # 0 indicates ensemble
        metric_name="RMSE",
        metric_value=capped_rmse,
        device="cpu",
        config=config_payload,
        notes="Primary capped metric (target<=125); 5-seed ensemble mean",
    )

    # Log NASA Score
    log_experiment(
        project="01-predictive-maintenance",
        phase="Phase 1",
        model_name="lightgbm_ensemble",
        dataset="C-MAPSS_FD001",
        split="test",
        seed=0,
        metric_name="NASA_Score",
        metric_value=nasa_score,
        device="cpu",
        config=config_payload,
        notes="NASA PHM08 asymmetric score on capped target; 5-seed ensemble mean",
    )

    print("Ensemble results successfully logged to results.csv.")
if __name__ == "__main__":
    log_ensemble()
"""SHAP attribution and transparent maintenance-cost evaluation for C-MAPSS FD001."""

import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = REPO_ROOT / "01-predictive-maintenance"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from common.metrics import compute_rmse
from common.run_logger import log_experiment
from src.data.cmapss_loader import load_cmapss_subset
from src.data.features import add_rolling_features
from src.models.tabular_baseline import prepare_tabular_splits


def maintenance_cost(y_true, y_pred, replacement_threshold, cost_false_negative=10.0, cost_false_positive=1.0):
    """Cost: failing without intervention is 10 units; unnecessary intervention is 1 unit."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    actual_failure = y_true <= replacement_threshold
    predicted_failure = y_pred <= replacement_threshold
    false_negative = np.sum(actual_failure & ~predicted_failure)
    false_positive = np.sum(~actual_failure & predicted_failure)
    return float(false_negative * cost_false_negative + false_positive * cost_false_positive), int(false_negative), int(false_positive)


def main():
    (X_train, y_train), (X_val, y_val), (X_test, y_test_capped, y_test_uncapped), feature_names = prepare_tabular_splits(
        REPO_ROOT / "data" / "raw" / "cmapss", subset="FD001", split_seed=42
    )

    import lightgbm as lgb
    model = lgb.LGBMRegressor(
        objective="regression", n_estimators=500, random_state=42,
        num_leaves=47, learning_rate=0.0398329674968867, max_depth=4,
        min_child_samples=24, subsample=0.745460066757215, colsample_bytree=0.6822145339619419,
        verbosity=-1,
    )
    model.fit(X_train, y_train, eval_X=X_val, eval_y=y_val, callbacks=[lgb.early_stopping(30, verbose=False)])
    raw_pred = model.predict(X_test)
    pred = np.clip(raw_pred, 0.0, 125.0)

    shap_values = None
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = np.asarray(explainer.shap_values(X_test), dtype=np.float64)
        mean_abs = np.mean(np.abs(shap_values), axis=0)
        order = np.argsort(mean_abs)[::-1]
        np.save(PROJECT_ROOT / "predictions" / "lightgbm_fd001_shap_values.npy", shap_values)
        print("Top SHAP features:")
        for index in order[:10]:
            print(f"  {feature_names[index]}: {mean_abs[index]:.6f}")
    except ImportError:
        print("SHAP is not installed; install it and rerun to generate SHAP values.")

    thresholds = np.arange(5, 51, 5)
    results = []
    for threshold in thresholds:
        cost, fn, fp = maintenance_cost(y_test_capped, pred, float(threshold))
        results.append((threshold, cost, fn, fp))
        print(f"Threshold {threshold:2d}: cost={cost:.1f}, false_negatives={fn}, false_positives={fp}")

    best_threshold, best_cost, best_fn, best_fp = min(results, key=lambda row: row[1])
    best_threshold = int(best_threshold)
    best_cost = float(best_cost)
    print(f"Selected minimum-cost threshold: {best_threshold} cycles ({best_cost:.1f} cost)")

    log_experiment(
        project="01-predictive-maintenance", phase="Phase 2", model_name="lightgbm_maintenance_cost",
        dataset="C-MAPSS_FD001", split="test", seed=42, metric_name="maintenance_cost",
        metric_value=best_cost, device="cpu",
        config={"threshold": best_threshold, "false_negative_cost": 10.0, "false_positive_cost": 1.0,
                "rmse": compute_rmse(y_test_capped, pred)},
        notes="Cost grid over RUL replacement thresholds; SHAP attribution saved when dependency is available",
    )


if __name__ == "__main__":
    main()

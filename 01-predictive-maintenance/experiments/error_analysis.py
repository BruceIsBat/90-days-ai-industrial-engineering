"""
experiments/error_analysis.py
Day 25 diagnostic: Degradation-regime error breakdown and worst-engine inspection
comparing the audited LightGBM 5-seed ensemble against the combined deep ensemble
on C-MAPSS FD001 terminal test predictions.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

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
    report_dir = PROJECT_ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    _, test_df, raw_truth = load_cmapss_subset(data_dir, subset="FD001", max_rul=125.0)
    if isinstance(raw_truth, pl.DataFrame):
        y_raw = raw_truth["rul"].to_numpy().astype(np.float64)
    else:
        y_raw = np.asarray(raw_truth, dtype=np.float64).reshape(-1)
    y_true = np.minimum(y_raw, 125.0)

    engine_meta = (
        test_df.group_by("unit_number")
        .agg(pl.col("time_cycles").max().alias("observed_cycles"))
        .sort("unit_number")
        .to_pandas()
    )

    models = {
        "lightgbm_ensemble": np.load(pred_dir / "lightgbm_fd001_ensemble.npy").reshape(-1),
        "deep_models_ensemble": np.load(pred_dir / "deep_models_fd001_ensemble.npy").reshape(-1),
    }
    for name, fname in [
        ("lstm_ensemble", "lstm_fd001_5seed_ensemble.npy"),
        ("cnn_ensemble", "cnn_fd001_5seed_ensemble.npy"),
        ("transformer_ensemble", "transformer_fd001_5seed_ensemble.npy"),
    ]:
        fpath = pred_dir / fname
        if fpath.exists():
            models[name] = np.load(fpath).reshape(-1)

    regimes = [
        ("early_gt_80", "Early Life (RUL > 80)", y_true > 80.0),
        ("mid_30_to_80", "Mid Life (30 < RUL <= 80)", (y_true > 30.0) & (y_true <= 80.0)),
        ("critical_le_30", "Critical (RUL <= 30)", y_true <= 30.0),
    ]

    print("=== Degradation-Stage Error Breakdown (C-MAPSS FD001, N=100 Test Engines) ===")
    regime_rows = []
    for model_name, y_pred in models.items():
        print(f"\nModel: {model_name} (Overall RMSE = {compute_rmse(y_true, y_pred):.4f})")
        for key, label, mask in regimes:
            yt = y_true[mask]
            yp = y_pred[mask]
            err = yp - yt
            rmse = compute_rmse(yt, yp)
            mae = float(np.mean(np.abs(err)))
            bias = float(np.mean(err))
            nasa = compute_nasa_score(yt, yp)
            print(
                f"  {label:28s} | n={mask.sum():2d} | "
                f"RMSE={rmse:7.4f} | MAE={mae:7.4f} | Bias={bias:+7.4f} | NASA={nasa:7.2f}"
            )
            regime_rows.append(
                {
                    "model": model_name,
                    "regime": label,
                    "n_engines": int(mask.sum()),
                    "rmse": round(rmse, 4),
                    "mae": round(mae, 4),
                    "mean_bias": round(bias, 4),
                    "nasa_score": round(nasa, 2),
                }
            )

            if model_name in ("lightgbm_ensemble", "deep_models_ensemble"):
                log_experiment(
                    project="01-predictive-maintenance",
                    phase="Phase 2",
                    model_name=model_name,
                    dataset="C-MAPSS_FD001",
                    split="test",
                    seed=42,
                    metric_name=f"RMSE_{key}",
                    metric_value=rmse,
                    device="cpu",
                    config={"regime": label, "n_engines": int(mask.sum()), "mae": mae, "bias": bias},
                    notes=f"Degradation-stage error analysis: {label}",
                )

    # Per-engine comparison table
    lgb_pred = models["lightgbm_ensemble"]
    deep_pred = models["deep_models_ensemble"]
    engine_df = engine_meta.copy()
    engine_df["raw_rul"] = y_raw
    engine_df["capped_rul"] = y_true
    engine_df["lgb_pred"] = np.round(lgb_pred, 2)
    engine_df["lgb_err"] = np.round(lgb_pred - y_true, 2)
    engine_df["deep_pred"] = np.round(deep_pred, 2)
    engine_df["deep_err"] = np.round(deep_pred - y_true, 2)
    engine_df["deep_abs_err"] = np.round(np.abs(deep_pred - y_true), 2)

    worst_deep = engine_df.sort_values("deep_abs_err", ascending=False).head(10)
    print("\n=== Top 10 Worst-Predicted Test Engines (Sorted by Deep Ensemble |Error|) ===")
    print(
        worst_deep[
            ["unit_number", "observed_cycles", "raw_rul", "capped_rul", "deep_pred", "deep_err", "lgb_pred", "lgb_err"]
        ].to_string(index=False)
    )

    out_csv = report_dir / "fd001_engine_error_breakdown.csv"
    engine_df.to_csv(out_csv, index=False)
    pd.DataFrame(regime_rows).to_csv(report_dir / "fd001_regime_summary.csv", index=False)
    print(f"\nSaved per-engine diagnostics to {out_csv}")


if __name__ == "__main__":
    main()

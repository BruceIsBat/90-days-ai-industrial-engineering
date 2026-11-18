"""Deep-ensemble and split-conformal uncertainty analysis for C-MAPSS FD001."""

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = REPO_ROOT / "01-predictive-maintenance"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from common.run_logger import log_experiment
from common.metrics import compute_rmse
from src.data.cmapss_loader import load_cmapss_subset


def ensemble_predictions(prediction_dir: Path, model_name: str, seeds: list[int]):
    arrays = []
    for seed in seeds:
        path = prediction_dir / f"{model_name}_fd001_seed_{seed}.npy"
        if not path.exists():
            raise FileNotFoundError(f"Missing prediction artifact: {path}")
        arrays.append(np.asarray(np.load(path), dtype=np.float64).reshape(-1))
    stacked = np.vstack(arrays)
    if not np.all(np.isfinite(stacked)):
        raise ValueError(f"Non-finite predictions for {model_name}")
    return stacked.mean(axis=0), stacked.std(axis=0, ddof=1) if stacked.shape[0] > 1 else np.zeros_like(stacked[0])


def split_conformal(y_true: np.ndarray, y_pred: np.ndarray, seed: int, alpha: float):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(y_true))
    n_cal = len(indices) // 2
    cal_idx, eval_idx = indices[:n_cal], indices[n_cal:]

    absolute_residuals = np.abs(y_true[cal_idx] - y_pred[cal_idx])
    quantile_level = min(1.0, np.ceil((len(cal_idx) + 1) * (1.0 - alpha)) / len(cal_idx))
    half_width = float(np.quantile(absolute_residuals, quantile_level, method="higher"))

    eval_error = np.abs(y_true[eval_idx] - y_pred[eval_idx])
    coverage = float(np.mean(eval_error <= half_width))
    return half_width, coverage, cal_idx, eval_idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--alpha", type=float, default=0.10)
    args = parser.parse_args()

    prediction_dir = PROJECT_ROOT / "predictions"
    data_dir = REPO_ROOT / "data" / "raw" / "cmapss"
    _, _, raw_truth = load_cmapss_subset(data_dir, subset="FD001", max_rul=125.0)
    y_true = np.minimum(np.asarray(raw_truth, dtype=np.float64), 125.0)

    ensembles = []
    for model_name in ("lstm", "cnn", "transformer"):
        mean, std = ensemble_predictions(prediction_dir, model_name, args.seeds)
        if len(mean) != len(y_true):
            raise ValueError(f"Prediction length mismatch for {model_name}: {len(mean)} != {len(y_true)}")
        ensembles.append((model_name, mean, std))

        np.save(prediction_dir / f"{model_name}_fd001_5seed_ensemble.npy", mean)
        rmse = compute_rmse(y_true, mean)
        log_experiment(
            project="01-predictive-maintenance", phase="Phase 2", model_name=f"{model_name}_ensemble",
            dataset="C-MAPSS_FD001", split="test", seed=42, metric_name="RMSE",
            metric_value=rmse, device="cpu",
            config={"seeds": args.seeds, "ensemble": "mean", "n_models": len(args.seeds)},
            notes="Mean of per-seed terminal test predictions",
        )

    ensemble_matrix = np.vstack([item[1] for item in ensembles])
    deep_mean = ensemble_matrix.mean(axis=0)
    deep_std = ensemble_matrix.std(axis=0, ddof=1)
    np.save(prediction_dir / "deep_models_fd001_ensemble.npy", deep_mean)
    np.save(prediction_dir / "deep_models_fd001_uncertainty.npy", deep_std)

    half_width, coverage, _, _ = split_conformal(y_true, deep_mean, seed=42, alpha=args.alpha)
    print(f"Deep ensemble RMSE: {compute_rmse(y_true, deep_mean):.4f}")
    print(f"Split-conformal half-width (alpha={args.alpha:.2f}): {half_width:.4f}")
    print(f"Held-out engine coverage: {coverage:.4%}")

    for model_name, mean, std in ensembles:
        model_half_width, model_coverage, _, _ = split_conformal(y_true, mean, seed=42, alpha=args.alpha)
        print(f"{model_name}: ensemble RMSE={compute_rmse(y_true, mean):.4f}, interval=±{model_half_width:.4f}, coverage={model_coverage:.4%}")

    log_experiment(
        project="01-predictive-maintenance", phase="Phase 2", model_name="deep_ensemble_conformal",
        dataset="C-MAPSS_FD001", split="test", seed=42, metric_name="coverage",
        metric_value=coverage, device="cpu",
        config={"alpha": args.alpha, "calibration_fraction": 0.5, "half_width": half_width},
        notes="Split-conformal sensitivity analysis on 100 test engines; calibration/evaluation indices fixed by seed",
    )


if __name__ == "__main__":
    main()

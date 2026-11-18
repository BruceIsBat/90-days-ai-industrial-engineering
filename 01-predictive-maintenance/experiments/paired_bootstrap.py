"""Paired engine-bootstrap comparison against the LightGBM FD001 ensemble."""

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = REPO_ROOT / "01-predictive-maintenance"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from common.metrics import compute_rmse
from common.run_logger import log_experiment
from src.data.cmapss_loader import load_cmapss_subset


def paired_bootstrap_rmse(y_true, baseline_pred, candidate_pred, seed=42, n_bootstrap=10_000):
    rng = np.random.default_rng(seed)
    n_engines = len(y_true)
    baseline_errors = (baseline_pred - y_true) ** 2
    candidate_errors = (candidate_pred - y_true) ** 2
    differences = np.empty(n_bootstrap, dtype=np.float64)

    for i in range(n_bootstrap):
        sampled = rng.integers(0, n_engines, size=n_engines)
        baseline_rmse = np.sqrt(np.mean(baseline_errors[sampled]))
        candidate_rmse = np.sqrt(np.mean(candidate_errors[sampled]))
        differences[i] = candidate_rmse - baseline_rmse

    low, high = np.percentile(differences, [2.5, 97.5])
    return differences, float(low), float(high)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prediction_dir = PROJECT_ROOT / "predictions"
    data_dir = REPO_ROOT / "data" / "raw" / "cmapss"
    _, _, raw_truth = load_cmapss_subset(data_dir, subset="FD001", max_rul=125.0)
    y_true = np.minimum(np.asarray(raw_truth, dtype=np.float64), 125.0)

    baseline_path = prediction_dir / "lightgbm_fd001_ensemble.npy"
    if not baseline_path.exists():
        raise FileNotFoundError(f"Missing baseline ensemble predictions: {baseline_path}")
    baseline_pred = np.load(baseline_path).reshape(-1)

    if baseline_pred.shape != y_true.shape:
        raise ValueError(f"Baseline prediction shape {baseline_pred.shape} != truth shape {y_true.shape}")

    print("Paired bootstrap over 100 test engines")
    print(f"Baseline LightGBM RMSE: {compute_rmse(y_true, baseline_pred):.4f}")

    threshold = 17.5434 * 0.95
    candidates = {
        "lstm": prediction_dir / "lstm_fd001_5seed_ensemble.npy",
        "cnn": prediction_dir / "cnn_fd001_5seed_ensemble.npy",
        "transformer": prediction_dir / "transformer_fd001_5seed_ensemble.npy",
        "deep_models": prediction_dir / "deep_models_fd001_ensemble.npy",
    }

    for name, path in candidates.items():
        if not path.exists():
            print(f"SKIP {name}: missing {path.name}")
            continue

        candidate_pred = np.load(path).reshape(-1)
        if candidate_pred.shape != y_true.shape:
            raise ValueError(f"{name} prediction shape {candidate_pred.shape} != truth shape {y_true.shape}")

        candidate_rmse = compute_rmse(y_true, candidate_pred)
        differences, low, high = paired_bootstrap_rmse(
            y_true, baseline_pred, candidate_pred,
            seed=args.seed, n_bootstrap=args.n_bootstrap,
        )

        relative_improvement = (compute_rmse(y_true, baseline_pred) - candidate_rmse) / compute_rmse(y_true, baseline_pred)
        if candidate_rmse <= threshold and high < 0:
            verdict = "win"
        elif candidate_rmse >= compute_rmse(y_true, baseline_pred):
            verdict = "loss"
        else:
            verdict = "inconclusive"

        print(
            f"{name:12s} RMSE={candidate_rmse:.4f} "
            f"delta 95% CI=[{low:.4f}, {high:.4f}] "
            f"relative improvement={relative_improvement:.2%} verdict={verdict}"
        )

        log_experiment(
            project="01-predictive-maintenance", phase="Phase 2", model_name=f"{name}_bootstrap",
            dataset="C-MAPSS_FD001", split="test", seed=args.seed,
            metric_name="bootstrap_rmse_delta_upper",
            metric_value=float(high), device="cpu",
            config={
                "n_bootstrap": args.n_bootstrap,
                "baseline": "lightgbm_fd001_ensemble",
                "candidate": name,
                "candidate_rmse": candidate_rmse,
                "baseline_rmse": compute_rmse(y_true, baseline_pred),
                "ci_low": float(low),
                "ci_high": float(high),
                "effect_threshold_rmse": threshold,
                "verdict": verdict,
            },
            notes="Paired 10,000-resample engine bootstrap; RMSE difference = candidate - baseline",
        )


if __name__ == "__main__":
    main()

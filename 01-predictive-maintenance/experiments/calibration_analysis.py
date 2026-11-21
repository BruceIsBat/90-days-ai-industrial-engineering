"""Reliability and calibration analysis for C-MAPSS conformal intervals."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = REPO_ROOT / "01-predictive-maintenance"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from common.run_logger import log_experiment
from src.data.cmapss_loader import load_cmapss_subset


def main():
    pred_dir = PROJECT_ROOT / "predictions"
    report_dir = PROJECT_ROOT / "reports"
    figure_dir = PROJECT_ROOT / "reports" / "figures"
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    _, _, raw_truth = load_cmapss_subset(REPO_ROOT / "data" / "raw" / "cmapss", subset="FD001", max_rul=125.0)
    y_true = np.minimum(np.asarray(raw_truth, dtype=np.float64), 125.0)
    prediction = np.load(pred_dir / "deep_models_fd001_ensemble.npy").reshape(-1)
    uncertainty = np.load(pred_dir / "deep_models_fd001_uncertainty.npy").reshape(-1)

    absolute_error = np.abs(prediction - y_true)
    quantiles = np.quantile(uncertainty, [0.25, 0.50, 0.75])
    bins = [-np.inf, *quantiles, np.inf]
    rows = []
    coverage = []

    for index in range(len(bins) - 1):
        mask = (uncertainty > bins[index]) & (uncertainty <= bins[index + 1])
        if not mask.any():
            continue
        width = float(np.quantile(uncertainty[mask], 0.90))
        empirical_coverage = float(np.mean(absolute_error[mask] <= width))
        coverage.append(empirical_coverage)
        rows.append({"bin": index + 1, "n_engines": int(mask.sum()),
                     "mean_uncertainty": float(np.mean(uncertainty[mask])),
                     "mean_absolute_error": float(np.mean(absolute_error[mask])),
                     "coverage": empirical_coverage})

    pd.DataFrame(rows).to_csv(report_dir / "fd001_uncertainty_calibration.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 5))
    nominal = np.arange(1, len(coverage) + 1)
    ax.plot(nominal, coverage, marker="o", label="Empirical coverage")
    ax.axhline(0.90, linestyle="--", color="black", label="Nominal 90%")
    ax.set_xlabel("Uncertainty quartile bin")
    ax.set_ylabel("Absolute-error coverage")
    ax.set_title("C-MAPSS Deep-Ensemble Calibration")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "fd001_uncertainty_calibration.png", dpi=200)

    mean_coverage = float(np.mean(coverage))
    print(f"Mean quartile-bin coverage: {mean_coverage:.4f}")
    log_experiment(project="01-predictive-maintenance", phase="Phase 2",
                   model_name="deep_ensemble_calibration", dataset="C-MAPSS_FD001",
                   split="test", seed=42, metric_name="mean_bin_coverage",
                   metric_value=mean_coverage, device="cpu",
                   config={"bins": 4, "uncertainty_source": "five-seed/std_across-model"},
                   notes="C-MAPSS uncertainty quartile coverage analysis")


if __name__ == "__main__":
    main()

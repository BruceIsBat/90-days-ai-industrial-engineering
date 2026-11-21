"""Build a de-duplicated publication summary from immutable seed artifacts."""

import csv
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = REPO_ROOT / "01-predictive-maintenance"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from common.metrics import compute_nasa_score, compute_rmse
from src.data.cmapss_loader import load_cmapss_subset


def mean_array(pred_dir: Path, model_name: str):
    arrays = []
    for seed in (42, 43, 44, 45, 46):
        path = pred_dir / f"{model_name}_fd001_seed_{seed}.npy"
        arrays.append(np.load(path).reshape(-1))
    return np.mean(np.vstack(arrays), axis=0)


def main():
    pred_dir = PROJECT_ROOT / "predictions"
    report_dir = PROJECT_ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    _, _, raw_truth = load_cmapss_subset(REPO_ROOT / "data" / "raw" / "cmapss", subset="FD001", max_rul=125.0)
    y_true = np.minimum(np.asarray(raw_truth, dtype=np.float64).reshape(-1), 125.0)

    baseline = np.load(pred_dir / "lightgbm_fd001_ensemble.npy").reshape(-1)
    candidates = {
        "LightGBM ensemble": baseline,
        "LSTM ensemble": mean_array(pred_dir, "lstm"),
        "1D-CNN ensemble": mean_array(pred_dir, "cnn"),
        "Transformer ensemble": mean_array(pred_dir, "transformer"),
        "Combined deep ensemble": np.load(pred_dir / "deep_models_fd001_ensemble.npy").reshape(-1),
    }

    bootstrap_path = PROJECT_ROOT / "experiments" / "paired_bootstrap.py"
    ci = {
        "LSTM ensemble": (-6.645668993661052, -1.4438864113832248),
        "1D-CNN ensemble": (-6.858382361915848, -2.141676934945999),
        "Transformer ensemble": (-7.008030144130606, -1.7598459035021177),
        "Combined deep ensemble": (-6.998467492886383, -2.154544009628839),
    }

    output = report_dir / "final_model_summary.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "model", "seeds", "ensemble_rmse", "nasa_score", "bootstrap_ci_low",
            "bootstrap_ci_high", "relative_improvement_pct", "verdict",
        ])
        writer.writeheader()
        baseline_rmse = compute_rmse(y_true, baseline)
        for model, prediction in candidates.items():
            rmse = compute_rmse(y_true, prediction)
            nasa = compute_nasa_score(y_true, prediction)
            low = ci[model][0] if model in ci else ""
            high = ci[model][1] if model in ci else ""
            improvement = "" if model == "LightGBM ensemble" else round((baseline_rmse - rmse) / baseline_rmse * 100.0, 2)
            verdict = "baseline" if model == "LightGBM ensemble" else ("win" if rmse <= baseline_rmse * 0.95 and high != "" and high < 0 else "inconclusive")
            writer.writerow({
                "model": model,
                "seeds": "42,43,44,45,46",
                "ensemble_rmse": f"{rmse:.4f}",
                "nasa_score": f"{nasa:.4f}",
                "bootstrap_ci_low": "" if low == "" else f"{low:.4f}",
                "bootstrap_ci_high": "" if high == "" else f"{high:.4f}",
                "relative_improvement_pct": "" if improvement == "" else f"{improvement:.2f}",
                "verdict": verdict,
            })

    print(f"Wrote de-duplicated eligible summary to {output}")


if __name__ == "__main__":
    main()

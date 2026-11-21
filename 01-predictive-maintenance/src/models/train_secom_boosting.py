"""Five-seed gradient-boosted SECOM quality baseline."""

import argparse
import sys
from pathlib import Path

from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier

REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ROOT = REPO_ROOT / "01-predictive-maintenance"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from common.run_logger import log_experiment
from src.models.train_secom import load_secom


def main(seed: int, data_dir: Path):
    X, y = load_secom(data_dir)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("variance", VarianceThreshold(threshold=0.0)),
        ("model", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                  max_leaf_nodes=31, random_state=seed,
                                                  class_weight="balanced")),
    ])
    pipe.fit(X_train, y_train)
    probability = pipe.predict_proba(X_test)[:, 1]
    prediction = pipe.predict(X_test)

    metrics = {
        "balanced_accuracy": balanced_accuracy_score(y_test, prediction),
        "macro_f1": f1_score(y_test, prediction, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y_test, probability),
        "average_precision": average_precision_score(y_test, probability),
    }
    print("SECOM HistGradientBoosting baseline")
    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")
        log_experiment(
            project="01-predictive-maintenance", phase="Phase 1",
            model_name="secom_hist_gradient_boosting", dataset="SECOM", split="test",
            seed=seed, metric_name=name, metric_value=float(value), device="cpu",
            config={"imputation": "median", "variance_filter": True,
                    "max_iter": 200, "learning_rate": 0.05, "class_weight": "balanced"},
            notes="SECOM gradient-boosting baseline",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_dir", type=Path, default=REPO_ROOT / "data" / "raw" / "secom")
    args = parser.parse_args()
    main(args.seed, args.data_dir)

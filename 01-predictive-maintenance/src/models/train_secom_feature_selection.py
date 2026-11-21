"""SECOM feature-selection and gradient-boosting comparison."""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier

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

    selector_model = ExtraTreesClassifier(n_estimators=200, random_state=seed,
                                          class_weight="balanced", n_jobs=-1)
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("selection", SelectFromModel(selector_model, threshold="median")),
        ("model", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                  random_state=seed, class_weight="balanced")),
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
    print("SECOM median-importance feature selection + gradient boosting")
    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")
        log_experiment(
            project="01-predictive-maintenance", phase="Phase 2",
            model_name="secom_selected_hist_gradient_boosting", dataset="SECOM",
            split="test", seed=seed, metric_name=name, metric_value=float(value),
            device="cpu", config={"feature_selection": "extra_trees_median_threshold",
                                  "learning_rate": 0.05, "max_iter": 200,
                                  "class_weight": "balanced"},
            notes="SECOM feature selection plus gradient boosting",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_dir", type=Path, default=REPO_ROOT / "data" / "raw" / "secom")
    args = parser.parse_args()
    main(args.seed, args.data_dir)

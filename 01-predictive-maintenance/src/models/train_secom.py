"""SECOM quality-classification pipeline with missing-value, imbalance, and model logging."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ROOT = REPO_ROOT / "01-predictive-maintenance"
sys.path.insert(0, str(REPO_ROOT))

from common.run_logger import log_experiment


def load_secom(data_dir: Path):
    data_file = data_dir / "secom.data"
    if not data_file.exists():
        for candidate in (data_dir / "secom.csv", data_dir / "secom.data.txt"):
            if candidate.exists():
                data_file = candidate
                break
    if not data_file.exists():
        raise FileNotFoundError(
            f"SECOM data not found. Place secom.data and secom_labels.csv in {data_dir}, "
            "or provide --label-file and --feature-file."
        )

    labels_file = data_dir / "secom_labels.csv"
    if labels_file.exists():
        if data_file.suffix == ".csv":
            X = pd.read_csv(data_file)
        else:
            X = pd.read_csv(data_file, sep=r"\s+", header=None, na_values=["NaN"])
            X.columns = [f"feature_{i + 1}" for i in range(X.shape[1])]
        y_frame = pd.read_csv(labels_file)
        y = y_frame.iloc[:, -1].to_numpy()
    else:
        frame = pd.read_csv(data_file, sep=r"\s+", header=None, na_values=["NaN"])
        if frame.shape[1] < 2:
            raise ValueError("SECOM data file did not parse into feature columns")
        label_candidate = data_dir / "secom_labels.txt"
        if not label_candidate.exists():
            raise FileNotFoundError(
                "SECOM .data contains features but no label file. Place secom_labels.csv or secom_labels.txt in " + str(data_dir)
            )
        y_frame = pd.read_csv(label_candidate, sep=r"\s+", header=None)
        X = frame
        y = y_frame.iloc[:, 0].to_numpy()

    y = pd.Series(y)
    unique = y.dropna().unique()
    if set(unique.tolist()) == {-1, 1}:
        y = (y == -1).astype(np.int64)
    elif set(unique.tolist()) == {0, 1}:
        y = y.astype(np.int64)
    else:
        y = y.astype(str).str.lower().isin(["fail", "failed", "-1", "true", "bad"]).astype(np.int64)
    X = X.replace([np.inf, -np.inf], np.nan)
    return X, y.to_numpy(dtype=np.int64)


def main(seed: int, data_dir: Path):
    X, y = load_secom(data_dir)
    if len(np.unique(y)) != 2:
        raise ValueError(f"SECOM target must contain two classes, found {np.unique(y).tolist()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=seed,
        )),
    ])
    pipe.fit(X_train, y_train)
    prob = pipe.predict_proba(X_test)[:, 1]
    pred = pipe.predict(X_test)

    metrics = {
        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y_test, prob),
        "average_precision": average_precision_score(y_test, prob),
    }

    print("SECOM logistic-regression baseline")
    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")
        log_experiment(
            project="01-predictive-maintenance", phase="Phase 2", model_name="secom_logistic_balanced",
            dataset="SECOM", split="test", seed=seed, metric_name=name,
            metric_value=float(value), device="cpu",
            config={"imputation": "median", "scaler": "standard", "class_weight": "balanced"},
            notes="SECOM class-imbalanced quality baseline",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_dir", type=Path, default=REPO_ROOT / "data" / "raw" / "secom")
    args = parser.parse_args()
    main(args.seed, args.data_dir)

"""
01-predictive-maintenance/src/models/train_cwru_classical.py
Classical ML baseline on engineered CWRU fault signals.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "01-predictive-maintenance"))

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split

from common.run_logger import log_experiment
from src.models.cwru_utils import build_feature_matrix, find_cwru_files, load_cwru_record, segment_signal


def infer_label_from_path(path: Path) -> str:
    stem = path.stem.lower()
    if any(token in stem for token in ["normal", "healthy"]):
        return "normal"
    if "inner" in stem:
        return "inner"
    if "outer" in stem:
        return "outer"
    if "ball" in stem:
        return "ball"
    return "unknown"


def train_cwru_classical(seed: int = 42, data_dir: str = "data/raw/cwru"):
    root = REPO_ROOT / data_dir
    files = find_cwru_files(root)
    if not files:
        raise FileNotFoundError(f"No CWRU files found under {root}.")

    X, y = [], []
    for path in files:
        if not path.is_file():
            continue
        signal, _ = load_cwru_record(path)
        segments = segment_signal(signal, window_size=256, stride=128)
        for seg in segments:
            X.append(seg)
            y.append(infer_label_from_path(path))

    if len(X) == 0:
        raise ValueError(f"No usable CWRU examples were extracted from {root}.")

    X_mat = build_feature_matrix(X)
    labels = sorted(set(y))
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    y_idx = np.asarray([label_to_idx[v] for v in y], dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X_mat,
        y_idx,
        test_size=0.2,
        random_state=seed,
        stratify=y_idx,
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=seed,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro", zero_division=0)

    print(f"CWRU classical RF accuracy: {acc:.4f}")
    print(f"CWRU classical RF macro F1: {f1:.4f}")
    print(classification_report(y_test, preds, target_names=[labels[i] for i in range(len(labels))], zero_division=0))

    log_experiment(
        project="01-predictive-maintenance",
        phase="Phase 2",
        model_name="cwru_rf",
        dataset="CWRU_bearing",
        split="test",
        seed=seed,
        metric_name="accuracy",
        metric_value=float(acc),
        device="cpu",
        config={"model": "random_forest", "window_size": 256, "stride": 128, "feature_set": "time_fft"},
        notes="Classical ML on engineered CWRU features",
    )

    log_experiment(
        project="01-predictive-maintenance",
        phase="Phase 2",
        model_name="cwru_rf",
        dataset="CWRU_bearing",
        split="test",
        seed=seed,
        metric_name="macro_f1",
        metric_value=float(f1),
        device="cpu",
        config={"model": "random_forest", "window_size": 256, "stride": 128, "feature_set": "time_fft"},
        notes="Classical ML on engineered CWRU features",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_dir", type=str, default="data/raw/cwru")
    args = parser.parse_args()

    train_cwru_classical(seed=args.seed, data_dir=args.data_dir)

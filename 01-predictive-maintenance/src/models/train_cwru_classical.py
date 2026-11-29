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

from common.run_logger import log_experiment
from src.models.cwru_utils import (
    build_feature_matrix,
    find_cwru_files,
    load_cwru_record,
    segment_signal,
    split_cwru_files,
)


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

    file_labels = [infer_label_from_path(path) for path in files]
    train_files, test_files = split_cwru_files(files, file_labels, seed=seed)

    def build_windows(source_files):
        windows = []
        window_labels = []
        for path in source_files:
            if not path.is_file():
                continue
            signal, _ = load_cwru_record(path)
            segments = segment_signal(signal, window_size=256, stride=128)
            label = infer_label_from_path(path)
            for segment in segments:
                windows.append(segment)
                window_labels.append(label)
        return windows, window_labels

    X_train, y_train_names = build_windows(train_files)
    X_test, y_test_names = build_windows(test_files)

    if not X_train or not X_test:
        raise ValueError("CWRU file split produced no usable training or test windows.")

    X_train_mat = build_feature_matrix(X_train)
    X_test_mat = build_feature_matrix(X_test)

    labels = sorted(set(y_train_names + y_test_names))
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    y_train = np.asarray([label_to_idx[v] for v in y_train_names], dtype=np.int64)
    y_test = np.asarray([label_to_idx[v] for v in y_test_names], dtype=np.int64)

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=seed,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X_train_mat, y_train)
    preds = model.predict(X_test_mat)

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

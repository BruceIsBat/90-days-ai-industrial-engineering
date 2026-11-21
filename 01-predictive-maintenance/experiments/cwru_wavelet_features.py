"""CWRU wavelet/CWT feature baseline."""

import sys
from pathlib import Path

import numpy as np
from scipy import signal
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = REPO_ROOT / "01-predictive-maintenance"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from common.run_logger import log_experiment
from src.models.cwru_utils import find_cwru_files, load_cwru_record, segment_signal
from src.models.train_cwru_classical import infer_label_from_path


def cwt_features(segment: np.ndarray):
    power_rows = []
    for width in range(1, 17):
        length = max(16, width * 8)
        x = np.arange(-length // 2, length // 2)
        scale = float(width)
        wavelet = np.exp(1j * 5.0 * x / scale) * np.exp(-0.5 * (x / scale) ** 2)
        coefficients = signal.fftconvolve(segment, wavelet[::-1].conjugate(), mode="same")
        power = np.abs(coefficients) ** 2
        power_rows.append(power)
    power = np.vstack(power_rows)
    return np.concatenate([power.mean(axis=1), power.std(axis=1), power.max(axis=1)])


def main():
    root = REPO_ROOT / "data" / "raw" / "cwru"
    files = find_cwru_files(root)
    if not files:
        raise FileNotFoundError(f"No CWRU files found under {root}")

    X, y = [], []
    labels = []
    for path in files:
        if not path.is_file():
            continue
        vibration, _ = load_cwru_record(path)
        label = infer_label_from_path(path)
        if label == "unknown":
            continue
        labels.append(label)
        for segment in segment_signal(vibration, window_size=256, stride=256):
            X.append(cwt_features(segment))
            y.append(label)

    unique = sorted(set(y))
    mapping = {label: index for index, label in enumerate(unique)}
    y = np.asarray([mapping[label] for label in y])
    X = np.asarray(X)

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=200, random_state=42,
                                   class_weight="balanced", n_jobs=-1)
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    accuracy = accuracy_score(y_test, prediction)
    macro_f1 = f1_score(y_test, prediction, average="macro", zero_division=0)
    print(f"CWRU CWT RF accuracy: {accuracy:.4f}")
    print(f"CWRU CWT RF macro F1: {macro_f1:.4f}")

    for metric_name, value in (("accuracy", accuracy), ("macro_f1", macro_f1)):
        log_experiment(project="01-predictive-maintenance", phase="Phase 2",
                       model_name="cwru_cwt_rf", dataset="CWRU_bearing", split="test",
                       seed=42, metric_name=metric_name, metric_value=float(value),
                       device="cpu", config={"feature": "morlet_cwt", "widths": 16,
                                             "window_size": 256},
                       notes="CWRU wavelet/CWT feature baseline")


if __name__ == "__main__":
    main()

"""
01-predictive-maintenance/src/models/train_cwru_cnn.py
1D-CNN fault classifier over raw CWRU vibration windows.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "01-predictive-maintenance"))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from common.run_logger import log_experiment
from src.models.cwru_utils import find_cwru_files, load_cwru_record, segment_signal


class CWRUCNN(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=9, padding=4),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.net(x))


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


def train_cwru_cnn(seed: int = 42, data_dir: str = "data/raw/cwru"):
    root = REPO_ROOT / data_dir
    files = find_cwru_files(root)
    if not files:
        raise FileNotFoundError(f"No CWRU files found under {root}.")

    X, y = [], []
    labels = []
    for path in files:
        if not path.is_file():
            continue
        signal, _ = load_cwru_record(path)
        segments = segment_signal(signal, window_size=256, stride=128)
        label = infer_label_from_path(path)
        labels.append(label)
        for seg in segments:
            X.append(seg)
            y.append(label)

    if len(X) == 0:
        raise ValueError(f"No usable CWRU segments were extracted from {root}.")

    unique_labels = sorted(set(y))
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    y_idx = np.asarray([label_to_idx[v] for v in y], dtype=np.int64)

    X_arr = np.asarray(X, dtype=np.float32)[:, None, :]
    X_train, X_test, y_train, y_test = train_test_split(
        X_arr,
        y_idx,
        test_size=0.2,
        random_state=seed,
        stratify=y_idx,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CWRUCNN(in_channels=1, num_classes=len(unique_labels)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    Xtr = torch.from_numpy(X_train).to(device)
    ytr = torch.from_numpy(y_train).to(device)
    Xte = torch.from_numpy(X_test).to(device)
    yte = torch.from_numpy(y_test).to(device)

    for epoch in range(25):
        model.train()
        optimizer.zero_grad()
        logits = model(Xtr)
        loss = criterion(logits, ytr)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(Xte)
        pred_idx = preds.argmax(dim=1).cpu().numpy()

    acc = accuracy_score(y_test, pred_idx)
    f1 = f1_score(y_test, pred_idx, average="macro", zero_division=0)

    print(f"CWRU CNN accuracy: {acc:.4f}")
    print(f"CWRU CNN macro F1: {f1:.4f}")

    log_experiment(
        project="01-predictive-maintenance",
        phase="Phase 2",
        model_name="cwru_cnn",
        dataset="CWRU_bearing",
        split="test",
        seed=seed,
        metric_name="accuracy",
        metric_value=float(acc),
        device=str(device),
        config={"model": "1d_cnn", "window_size": 256, "stride": 128, "raw_signal": True},
        notes="1D-CNN on raw CWRU vibration windows",
    )

    log_experiment(
        project="01-predictive-maintenance",
        phase="Phase 2",
        model_name="cwru_cnn",
        dataset="CWRU_bearing",
        split="test",
        seed=seed,
        metric_name="macro_f1",
        metric_value=float(f1),
        device=str(device),
        config={"model": "1d_cnn", "window_size": 256, "stride": 128, "raw_signal": True},
        notes="1D-CNN on raw CWRU vibration windows",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_dir", type=str, default="data/raw/cwru")
    args = parser.parse_args()

    train_cwru_cnn(seed=args.seed, data_dir=args.data_dir)

"""
01-predictive-maintenance/src/models/cwru_utils.py
Utility loader for CWRU bearing-fault datasets.
"""

import re
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
from scipy.io import loadmat


def find_cwru_files(root: Path) -> List[Path]:
    if not root.exists():
        return []
    patterns = ("**/*.mat", "**/*.csv", "**/*.txt")
    files: List[Path] = []
    for pattern in patterns:
        files.extend(root.glob(pattern))
    files = sorted({p for p in files if p.is_file()})
    return files


def _extract_signal(payload) -> np.ndarray:
    if isinstance(payload, np.ndarray):
        arr = payload
        if arr.ndim == 0:
            return arr.reshape(1)
        return np.asarray(arr, dtype=np.float64)

    if isinstance(payload, (list, tuple)):
        return np.asarray(payload, dtype=np.float64)

    raise TypeError(f"Unsupported CWRU payload type: {type(payload)}")


def load_cwru_record(path: Path) -> Tuple[np.ndarray, str]:
    """Load a single CWRU waveform and infer a simple label from its path."""
    suffix = path.suffix.lower()
    label = re.sub(r"[^A-Za-z0-9]+", "_", path.stem).strip("_").lower()

    if suffix == ".mat":
        mat = loadmat(path, squeeze_me=True, struct_as_record=False)
        candidate_keys = ["X", "x", "data", "sig", "signal", "values"]
        chosen = None
        for key in candidate_keys:
            if key in mat:
                chosen = mat[key]
                break
        if chosen is None:
            for key, value in mat.items():
                if key.startswith("__"):
                    continue
                if isinstance(value, np.ndarray):
                    chosen = value
                    break
        if chosen is None:
            raise ValueError(f"Could not locate waveform data inside {path}")
        signal = _extract_signal(chosen)
        return signal, label

    if suffix in {".csv", ".txt"}:
        arr = np.loadtxt(path, delimiter=",", ndmin=1)
        return np.asarray(arr, dtype=np.float64), label

    raise ValueError(f"Unsupported file type for CWRU record: {path}")


def segment_signal(signal: np.ndarray, window_size: int = 256, stride: int = 128) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float64).ravel()
    if signal.size < window_size:
        padded = np.zeros(window_size, dtype=np.float64)
        padded[: signal.size] = signal
        return padded[np.newaxis, :]

    windows = []
    for start in range(0, signal.size - window_size + 1, stride):
        windows.append(signal[start : start + window_size])
    if not windows:
        windows = [signal[:window_size]]
    return np.stack(windows, axis=0)


def extract_time_features(signal: np.ndarray) -> np.ndarray:
    x = np.asarray(signal, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError("Empty signal cannot produce features.")
    mean = np.mean(x)
    std = np.std(x)
    rms = np.sqrt(np.mean(x ** 2))
    skew = np.mean(((x - mean) / (std + 1e-8)) ** 3)
    kurt = np.mean(((x - mean) / (std + 1e-8)) ** 4)
    peak = np.max(np.abs(x))
    return np.asarray([mean, std, rms, skew, kurt, peak], dtype=np.float64)


def extract_fft_features(signal: np.ndarray, n_bins: int = 32) -> np.ndarray:
    x = np.asarray(signal, dtype=np.float64).ravel()
    spec = np.fft.rfft(x)
    magnitudes = np.abs(spec)
    if magnitudes.size < n_bins:
        padded = np.zeros(n_bins, dtype=np.float64)
        padded[: magnitudes.size] = magnitudes
        return padded
    return magnitudes[:n_bins]


def build_feature_matrix(signals: Iterable[np.ndarray]) -> np.ndarray:
    features = []
    for sig in signals:
        time_feats = extract_time_features(sig)
        fft_feats = extract_fft_features(sig)
        features.append(np.concatenate([time_feats, fft_feats]))
    return np.asarray(features, dtype=np.float64)


def split_cwru_dataset(
    files: List[Path], test_size: float = 0.2, random_state: int = None
) -> Tuple[List[Path], List[Path]]:
    """Split the CWRU dataset files into training and testing sets."""
    if not files:
        return [], []

    # Extract labels from file names for stratified splitting
    labels = [re.sub(r"[^A-Za-z0-9]+", "_", f.stem).strip("_").lower() for f in files]

    # Perform stratified split
    train_files, test_files = train_test_split(
        list(zip(files, labels)), test_size=test_size, random_state=random_state, stratify=labels
    )

    return [f[0] for f in train_files], [f[0] for f in test_files]


def split_cwru_files(files: Iterable[Path], labels: Iterable[str], seed: int = 42, test_size: float = 0.2):
    """Split source CWRU files before window extraction to prevent window leakage."""
    files = list(files)
    labels = list(labels)
    if len(files) != len(labels):
        raise ValueError("files and labels must have the same length")
    if len(files) < 2:
        raise ValueError("Need at least 2 CWRU source files")

    rng = np.random.default_rng(seed)
    grouped = {}
    for path, label in zip(files, labels):
        grouped.setdefault(label, []).append(path)

    train_files = []
    test_files = []
    for group in grouped.values():
        group = list(group)
        rng.shuffle(group)
        n_test = max(1, int(round(len(group) * test_size)))
        n_test = min(n_test, len(group) - 1)
        test_files.extend(group[:n_test])
        train_files.extend(group[n_test:])

    return train_files, test_files

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = REPO_ROOT / "01-predictive-maintenance"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.uncertainty_conformal import split_conformal


def test_split_conformal_returns_valid_outputs():
    rng = np.random.default_rng(7)
    y_true = rng.normal(60, 20, 100)
    y_pred = y_true + rng.normal(0, 5, 100)

    half_width, coverage, cal_idx, eval_idx = split_conformal(y_true, y_pred, seed=42, alpha=0.10)

    assert half_width >= 0
    assert 0.0 <= coverage <= 1.0
    assert len(cal_idx) == 50
    assert len(eval_idx) == 50
    assert len(set(cal_idx).intersection(eval_idx)) == 0

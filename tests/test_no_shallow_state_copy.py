"""Guard: best-checkpoint snapshots must be cloned.

`model.state_dict().copy()` is a shallow copy: the tensors still alias the live
parameters, so "restoring the best model" silently restores the last epoch.
"""
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parents[1] / "01-predictive-maintenance" / "src" / "models"


def test_no_shallow_state_dict_copy():
    offenders = [
        p.name for p in MODELS_DIR.glob("*.py")
        if "state_dict().copy()" in p.read_text(encoding="utf-8")
    ]
    assert offenders == [], f"shallow state_dict copy in: {offenders}"

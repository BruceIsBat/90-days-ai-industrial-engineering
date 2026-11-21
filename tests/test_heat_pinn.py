import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "02-physics-informed-ml" / "src" / "pinn_heat.py"
SPEC = importlib.util.spec_from_file_location("heat_pinn_test_module", MODULE_PATH)
heat_pinn = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = heat_pinn
SPEC.loader.exec_module(heat_pinn)

HeatConfig = heat_pinn.HeatConfig
HeatPINN = heat_pinn.HeatPINN
exact_solution = heat_pinn.exact_solution
pde_residual = heat_pinn.pde_residual
train = heat_pinn.train


def test_exact_heat_solution_satisfies_boundaries_and_initial_condition():
    x = np.linspace(0.0, 1.0, 21)
    truth_initial = exact_solution(x, np.zeros_like(x), alpha=0.1)
    truth_left = exact_solution(np.zeros(10), np.linspace(0.0, 1.0, 10), alpha=0.1)
    truth_right = exact_solution(np.ones(10), np.linspace(0.0, 1.0, 10), alpha=0.1)

    assert np.allclose(truth_initial, np.sin(np.pi * x))
    assert np.allclose(truth_left, 0.0)
    assert np.allclose(truth_right, 0.0)


def test_pde_residual_has_correct_shape():
    model = HeatPINN(hidden_dim=8, num_layers=2)
    coordinates = torch.tensor([[0.25, 0.5], [0.75, 0.25]], dtype=torch.float32, requires_grad=True)
    residual = pde_residual(model, coordinates, alpha=0.1)

    assert residual.shape == (2, 1)
    assert torch.isfinite(residual).all()


def test_basic_heat_training_reduces_or_records_loss():
    config = HeatConfig(seed=7, epochs=20, n_initial=32, n_boundary=32, n_collocation=128)
    model, history = train(config)

    assert isinstance(model, HeatPINN)
    assert len(history) == 2
    assert history[-1]["epoch"] == 19
    assert np.isfinite(history[-1]["loss"])

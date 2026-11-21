"""Minimal one-dimensional heat-equation PINN for the 90-day project."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


class HeatPINN(nn.Module):
    def __init__(self, hidden_dim: int = 32, num_layers: int = 3):
        super().__init__()
        layers = [nn.Linear(2, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        return self.network(coordinates)


@dataclass
class HeatConfig:
    alpha: float = 0.1
    x_min: float = 0.0
    x_max: float = 1.0
    t_max: float = 1.0
    seed: int = 42
    epochs: int = 3000
    learning_rate: float = 1e-3
    n_initial: int = 256
    n_boundary: int = 256
    n_collocation: int = 4096


def exact_solution(x: np.ndarray, t: np.ndarray, alpha: float) -> np.ndarray:
    return np.sin(np.pi * x) * np.exp(-alpha * np.pi**2 * t)


def sample_training_points(config: HeatConfig, seed: int):
    rng = np.random.default_rng(seed)

    x_initial = rng.uniform(config.x_min, config.x_max, (config.n_initial, 1)).astype(np.float32)
    t_initial = np.zeros((config.n_initial, 1), dtype=np.float32)
    u_initial = np.sin(np.pi * x_initial).astype(np.float32)

    x_boundary = np.array([[config.x_min], [config.x_max]], dtype=np.float32)
    t_boundary = rng.uniform(0.0, config.t_max, (config.n_boundary, 1)).astype(np.float32)
    x_boundary = np.vstack([x_boundary if i == 0 else x_boundary for i in range(1)])
    boundary_x = np.where(rng.integers(0, 2, size=(config.n_boundary, 1)) == 0,
                          config.x_min, config.x_max).astype(np.float32)
    u_boundary = np.zeros((config.n_boundary, 1), dtype=np.float32)

    x_collocation = rng.uniform(config.x_min, config.x_max, (config.n_collocation, 1)).astype(np.float32)
    t_collocation = rng.uniform(0.0, config.t_max, (config.n_collocation, 1)).astype(np.float32)

    return (
        torch.from_numpy(np.hstack([x_initial, t_initial])),
        torch.from_numpy(u_initial),
        torch.from_numpy(np.hstack([boundary_x, t_boundary])),
        torch.from_numpy(u_boundary),
        torch.from_numpy(np.hstack([x_collocation, t_collocation])),
    )


def pde_residual(model: HeatPINN, coordinates: torch.Tensor, alpha: float) -> torch.Tensor:
    if not coordinates.requires_grad:
        coordinates = coordinates.detach().requires_grad_(True)
    u = model(coordinates)
    u_t = torch.autograd.grad(u, coordinates, grad_outputs=torch.ones_like(u), create_graph=True)[0][:, 1:2]
    u_x = torch.autograd.grad(u, coordinates, grad_outputs=torch.ones_like(u), create_graph=True)[0][:, 0:1]
    u_xx = torch.autograd.grad(u_x, coordinates, grad_outputs=torch.ones_like(u_x), create_graph=True)[0][:, 0:1]
    return u_t - alpha * u_xx


def train(config: HeatConfig):
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    model = HeatPINN()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    initial_xy, initial_u, boundary_xy, boundary_u, collocation_xy = sample_training_points(config, config.seed)
    initial_xy.requires_grad_(True)
    boundary_xy.requires_grad_(True)
    collocation_xy.requires_grad_(True)

    mse = nn.MSELoss()
    history = []
    for epoch in range(config.epochs):
        optimizer.zero_grad()
        initial_pred = model(initial_xy)
        boundary_pred = model(boundary_xy)
        residual = pde_residual(model, collocation_xy, config.alpha)

        loss_initial = mse(initial_pred, initial_u)
        loss_boundary = mse(boundary_pred, boundary_u)
        loss_pde = mse(residual, torch.zeros_like(residual))
        loss = loss_initial + loss_boundary + loss_pde
        loss.backward()
        optimizer.step()

        if epoch % 100 == 0 or epoch == config.epochs - 1:
            history.append({
                "epoch": epoch,
                "loss": float(loss.detach()),
                "initial": float(loss_initial.detach()),
                "boundary": float(loss_boundary.detach()),
                "pde": float(loss_pde.detach()),
            })

    return model, history


def evaluate(model: HeatPINN, config: HeatConfig):
    x = np.linspace(config.x_min, config.x_max, 101, dtype=np.float32)
    t = np.linspace(0.0, config.t_max, 101, dtype=np.float32)
    xx, tt = np.meshgrid(x, t)
    coordinates = np.column_stack([xx.ravel(), tt.ravel()]).astype(np.float32)

    model.eval()
    with torch.no_grad():
        prediction = model(torch.from_numpy(coordinates)).numpy().reshape(tt.shape)
    truth = exact_solution(xx, tt, config.alpha)
    absolute_error = np.abs(prediction - truth)
    return {
        "rmse": float(np.sqrt(np.mean((prediction - truth) ** 2))),
        "max_abs_error": float(absolute_error.max()),
        "prediction": prediction,
        "truth": truth,
        "x": x,
        "t": t,
    }

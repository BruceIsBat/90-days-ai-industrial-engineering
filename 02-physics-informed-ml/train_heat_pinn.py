"""Train and evaluate the basic 1-D heat-equation PINN."""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = REPO_ROOT / "02-physics-informed-ml"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from common.run_logger import log_experiment
from src.pinn_heat import HeatConfig, evaluate, train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()

    config = HeatConfig(seed=args.seed, epochs=args.epochs, learning_rate=args.learning_rate)
    model, history = train(config)
    result = evaluate(model, config)

    figure_dir = PROJECT_ROOT / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    report_dir = PROJECT_ROOT / "notebooks"
    report_dir.mkdir(parents=True, exist_ok=True)

    model_path = PROJECT_ROOT / "configs" / "heat_pinn.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    import torch
    torch.save(model.state_dict(), model_path)

    history_path = PROJECT_ROOT / "configs" / "heat_pinn_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"Final loss: {history[-1]['loss']:.8f}")
    print(f"Test-grid RMSE: {result['rmse']:.8f}")
    print(f"Test-grid max absolute error: {result['max_abs_error']:.8f}")

    log_experiment(
        project="02-physics-informed-ml",
        phase="Phase 3",
        model_name="heat_pinn_basics",
        dataset="synthetic_1d_heat",
        split="test",
        seed=args.seed,
        metric_name="RMSE",
        metric_value=result["rmse"],
        device="cpu",
        config={
            "alpha": config.alpha,
            "epochs": config.epochs,
            "learning_rate": config.learning_rate,
            "n_initial": config.n_initial,
            "n_boundary": config.n_boundary,
            "n_collocation": config.n_collocation,
        },
        notes="Basic manufactured-solution heat-equation PINN; PDE residual u_t-alpha*u_xx",
    )


if __name__ == "__main__":
    main()

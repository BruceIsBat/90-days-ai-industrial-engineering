# Physics-Informed Machine Learning

**Status:** warm-up only (a 1-D heat-equation PINN). The project question and dataset are not frozen, and work is paused until after the Project 1 paper.

## Basic 1-D heat PINN

This project starts with a manufactured-solution implementation of the heat equation:

$$u_t = \alpha u_{xx}, \qquad u(0,t)=u(1,t)=0, \qquad u(x,0)=\sin(\pi x)$$

The exact solution is:

$$u(x,t)=\sin(\pi x)e^{-\alpha\pi^2t}$$

The PINN trains from initial-condition samples, boundary-condition samples, and PDE collocation points. It reports RMSE and maximum absolute error on a fixed grid.

## Run

```bash
source .venv/bin/activate
python3 02-physics-informed-ml/train_heat_pinn.py --seed 42 --epochs 3000
```

## Outputs

- `configs/heat_pinn.pt`: trained model state
- `configs/heat_pinn_history.json`: loss history
- `results.csv`: experiment RMSE row

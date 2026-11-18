# Benchmark Pre-Registration: 90 Days of AI in Industrial Engineering

## Project 1: Remaining Useful Life (RUL) Estimation on NASA C-MAPSS FD001
- **Status**: Draft v1
- **Date Registered**: Draft written 2026-10-09; frozen at the commit tagged prereg-v1
- **Benchmark Baseline**: Audited 5-seed LightGBM ensemble (seeds 42–46) on rolling temporal features
- **Baseline Performance**: **17.5434 Capped RMSE** (FD001 capped at 125 cycles)

### Pre-Registered Hypotheses
We test whether deep sequence architectures (LSTM, 1D-CNN) outperform a tuned gradient-boosted tabular baseline when evaluated under strict trajectory isolation.

### Minimum Effect Size
- **Threshold**: Minimum **5.0% relative improvement** in primary test RMSE over the LightGBM baseline:
-   $$\text{Target RMSE} \le 17.5434 \times (1 - 0.05) = 16.6662 \text{ cycles}$$

### Decision Criteria (The Three Outcomes)
Evaluated across 10,000 paired bootstrap resamples on the 100 terminal test engine predictions:
1. **Win**: Candidate model test RMSE $\le 16.6662$ AND the upper bound of the 95% bootstrap confidence interval of the error difference strictly excludes zero ($\Delta_{97.5\%} < 0$).
2. **Inconclusive**: Candidate improves test RMSE by $\ge 5\%$, but the bootstrap CI crosses zero ($\Delta_{97.5\%} \ge 0$), or point estimate improvement is between $0\%$ and $5\%$.
3. **Loss**: Candidate model test RMSE is worse than or equal to the LightGBM baseline ($17.5434$).

### Compute & Hyperparameter Parity
- Project 1 evaluates one architecture: an LSTM, with a fixed configuration and no tuning: hidden size 64, 2 layers, learning rate 0.001, batch size 256, window 30, targets divided by 125 during training.
- Training stops early if validation loss fails to improve for 20 consecutive epochs.
- The LightGBM baseline was tuned (50 Optuna trials). The LSTM is not. This favors the baseline.
- Any tuning or other architecture (for example a 1D-CNN) will be added later as a separate, dated amendment, and will not count toward this registration.
- Other fixed settings: dropout 0.2, maximum 50 epochs, Adam optimizer, MSE loss, validation set = 20% of training engines (split by engine, seed per run). Seeds 42-46.

---

## Project 2: Physics-Informed Neural Networks for Chemical Reactor Thermal Dynamics
- **Status**: Draft, revise before start date
- **Target System**: Continuous Stirred-Tank Reactor (CSTR) non-linear dynamics
- **Baseline**: Standard numerical ODE solver (Runge-Kutta 4th order) & unconstrained MLP
- **Hypothesis**: PINN loss formulation preserves thermodynamic energy conservation bounds under noisy sensor regimes.

---

## Project 3: Reinforcement Learning for Job Shop Scheduling (JSSP)
- **Status**: Draft, revise before start date
- **Target Benchmark**: Taillard JSSP benchmark instances
- **Baseline**: Priority Dispatching Rules (FIFO, SPT, MWKR) & OR-Tools CP-SAT solver
- **Hypothesis**: PPO agent achieves lower makespan ($C_{\max}$) within 100ms inference time budgets compared to heuristic dispatching.
### Amendment v1.1 (2026-11-18) — Deep Architecture & Schedule Parity
- **Models Evaluated**: LSTM (`hidden_dim=64`, `num_layers=2`), 1D-CNN (`CMAPSSCNN`), and Transformer encoder (`d_model=64`, `nhead=4`, `num_layers=2`), plus an equal-weight ensemble across the three architectures (`deep_models`).
- **Training Schedule**: Maximum `150` epochs, early stopping patience `20` on validation MSE, Adam (`lr=1e-3`), `batch_size=256`, `window_size=30`, targets scaled by `1/125.0`, seeds `42–46`.
- **Decision Rule Unchanged**: Win requires 5-seed ensemble Capped RMSE $\le 16.6662$ and 10,000-resample paired bootstrap 95% CI upper bound $\Delta_{97.5\%} < 0$.

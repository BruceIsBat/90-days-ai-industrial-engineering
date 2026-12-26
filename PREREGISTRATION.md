# Benchmark Pre-Registration: 90 Days of AI in Industrial Engineering

## Project 1: Remaining Useful Life (RUL) Estimation on NASA C-MAPSS FD001
- **Status**: Frozen at tag `prereg-v1.1`; amended by v1.1 and v1.2 below
- **Date Registered**: Draft written 2026-10-09; the corrected rule was frozen at the commit tagged `prereg-v1.1` (`prereg-v1` holds a superseded baseline, see `docs/tag_history.md`)
- **Benchmark Baseline**: Audited 5-seed LightGBM ensemble (seeds 42–46) on rolling temporal features
- **Baseline Performance**: **17.5434 Capped RMSE** (FD001 capped at 125 cycles)

### Pre-Registered Hypotheses
I test whether deep sequence architectures (LSTM, 1D-CNN) outperform a tuned gradient-boosted tabular baseline when evaluated under strict trajectory isolation.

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

### Amendment v1.1 (2026-11-18) — Deep Architecture & Schedule Parity
- **Models Evaluated**: LSTM (`hidden_dim=64`, `num_layers=2`), 1D-CNN (`CMAPSSCNN`), and Transformer encoder (`d_model=64`, `nhead=4`, `num_layers=2`), plus an equal-weight ensemble across the three architectures (`deep_models`).
- **Training Schedule**: Maximum `150` epochs, early stopping patience `20` on validation MSE, Adam (`lr=1e-3`), `batch_size=256`, `window_size=30`, targets scaled by `1/125.0`, seeds `42–46`.
- **Decision Rule Unchanged**: Win requires 5-seed ensemble Capped RMSE $\le 16.6662$ and 10,000-resample paired bootstrap 95% CI upper bound $\Delta_{97.5\%} < 0$.

---

### Amendment v1.2 (2026-11-30; fix commit c813e04, final run commit 03f7f2d): final-run protocol and disclosures

This amendment is written after Amendment v1.1 and after all exploratory results were seen. It does not change the decision rule.

**Disclosures**
1. **LSTM checkpoint bug.** `train_lstm.py` kept the "best" checkpoint with `model.state_dict().copy()`, a shallow copy that aliases the live weights. Early stopping therefore evaluated the last-epoch weights, not the best-validation weights. CNN and Transformer cloned correctly. The bug is fixed (cloned snapshot) and guarded by `tests/test_no_shallow_state_copy.py`. Every LSTM row logged before this commit is superseded.
2. **Dirty hashes.** Trainers wrote tracked `predictions/*.npy` files before logging, so every deep-model row in `results.csv` before this commit carries a `-dirty` hash, including rows from commits whose messages say "clean-tree". Prediction files are now untracked.
3. **Scope of the preregistration.** Only a single fixed, untuned LSTM was preregistered (50 epochs). The 150-epoch schedule (v1.1), the CNN, the Transformer and the combined ensemble were added after results were seen and are **exploratory**. LSTM tuning (`tune_lstm.py`) was run exploratorily and is not used in the final run.
4. **Repeated test logging.** The ledger contains multiple test-split RMSE rows per model-seed from reruns during development. They are exploratory and not eligible.

**Final-run protocol (this is the evidence the paper reports)**
- Run `scripts/run_final.sh` on a clean committed tree. LightGBM is not retrained; its frozen predictions (baseline RMSE 17.5434) are reused.
- LSTM, CNN and Transformer: seeds 42-46, 150 epochs max, early stopping patience 20, Adam lr 1e-3, batch 256, window 30, targets scaled by 1/125, checkpoint chosen on validation loss only, test evaluated once per run.
- Eligible rows: `commit_hash` equals the final run commit with no `-dirty` suffix, exactly one test RMSE row per model per seed, verified by `scripts/check_ledger.py`.
- Verdicts: unchanged (win = RMSE <= 16.6662 and bootstrap upper bound < 0; loss = RMSE >= 17.5434; otherwise inconclusive). Only the LSTM verdict is confirmatory (with the deviations in item 3); CNN, Transformer and the combined ensemble are reported as exploratory.
- Results are reported whatever they are. If the corrected LSTM no longer wins, the paper says so.

---

**Editorial correction (2026-12-01), no substantive change.** Amendment v1.1 was misplaced after the Project 3 section; it is moved here under Project 1, where it applies. The header status and tag reference were updated to match `docs/tag_history.md`, and Amendment v1.2 now names the final-run commit. Disclosure added: the LightGBM ensemble RMSE and NASA rows appear twice at commit `03f7f2d` (identical values, `results.csv` lines 388-389 and 412-413). `scripts/check_ledger.py` checks that rows exist, not that they are unique.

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

### Amendment v1.3 (2026-12-26): correction of the record about the original preregistration

This amendment corrects item 3 of Amendment v1.2. It does not change the decision rule.

1. The text frozen at `prereg-v1` (commit 95f78f7, 2026-10-10; tagged 2026-10-16 at 2653e91; baseline corrected in c03885f the same day) named the LSTM and the 1D-CNN, promised the neural architectures an identical 50-trial Optuna tuning budget, and set early stopping at 20 epochs. It fixed no model configuration and no maximum number of epochs. `docs/evaluation_protocol.md` gave the window length only as an example (L = 30).
2. Commit a17c10c (2026-11-18 16:16 +0100), written after deep-model results were seen, removed the tuning-parity sentence and replaced it with a fixed, untuned LSTM configuration and a maximum of 50 epochs. The statement in v1.2 that only a single fixed, untuned LSTM (50 epochs) was preregistered describes that rewritten text, not the text frozen at `prereg-v1`.
3. The first committed LSTM training script (3cd0e88, 2026-10-21) defaults to 150 epochs.
4. Consequently no deep-model result is treated as confirmatory. The baseline (17.5434), the threshold (16.6662) and the decision rule were fixed before any deep-model result was logged. The model configurations were not.

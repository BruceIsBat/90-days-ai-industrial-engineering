# Project 1 report: RUL prediction on C-MAPSS FD001

**Evidence:** commit `03f7f2d` (tag `final-v1`), audited by `scripts/check_ledger.py`. Everything not marked exploratory below comes from that run. FD001 only, simulated data, benchmark scale.

## Question

Do an LSTM, a 1D-CNN and a Transformer predict remaining useful life (RUL) better than a tuned LightGBM baseline on NASA C-MAPSS FD001, under the decision rule in `PREREGISTRATION.md`?

## Protocol

- **Data:** FD001, 100 training engines and 100 test engines. RUL capped at 125 cycles. Test prediction at the terminal cycle of each test engine.
- **Split:** 80/20 engine-grouped train/validation. LightGBM uses one fixed split (seed 42) for all five seeds. The deep models draw a different split per seed, so per-seed spreads are not comparable across model families.
- **Metric:** capped RMSE (primary), NASA asymmetric score (secondary).
- **Seeds:** 42-46. Ensembles are the mean of the five per-seed predictions.
- **Decision rule:** win = ensemble RMSE <= 16.6662 (5% below the baseline) and the 95% paired engine-bootstrap CI of the RMSE difference (10,000 resamples over the 100 test engines) has an upper bound below 0. Loss = RMSE >= 17.5434. Anything between is inconclusive.
- **Baseline:** LightGBM, rolling mean/std features over windows 5, 10 and 20, 50 Optuna trials per seed. Frozen 5-seed ensemble RMSE 17.5434.

## Results (final run)

| Model | Per-seed RMSE (mean +/- std) | 5-seed ensemble RMSE | Change vs LightGBM | 95% CI of RMSE difference | Rule | Status |
|---|---|---|---|---|---|---|
| LSTM | 13.52 +/- 0.23 | 13.167 | -24.95% | [-7.03, -1.74] | win | confirmatory (disclosed deviations) |
| 1D-CNN | 13.82 +/- 0.67 | 13.074 | -25.48% | [-6.86, -2.14] | win | exploratory |
| Transformer | 13.53 +/- 0.68 | 13.189 | -24.82% | [-7.01, -1.76] | win | exploratory |
| Combined (15 models) | - | 12.893 | -26.51% | [-7.11, -2.18] | win | exploratory |

- Per-seed test RMSE, seeds 42-46. LSTM: 13.291, 13.519, 13.839, 13.661, 13.309. CNN: 13.666, 14.589, 14.230, 12.826, 13.810. Transformer: 13.416, 13.196, 14.710, 13.016, 13.294.
- Only the LSTM was preregistered (with the deviations listed in Amendment v1.2). CNN, Transformer and the combined ensemble were added after results were seen. The combined ensemble has 15 models against the baseline's 5.
- The per-seed spreads of the three deep models overlap, so the models are not ranked against each other.
- NASA score (secondary): mean per-seed score is 327 (LSTM), 333 (CNN) and 333 (Transformer). LightGBM ensemble: 856. The final run did not log deep-ensemble NASA scores, and a per-seed mean is not comparable to an ensemble score. Compare NASA scores only after regenerating the summary (see below).

## Exploratory robustness check: matched context for the baseline

The deep models see 30 cycles of context, while the frozen LightGBM baseline's longest rolling window is 20. Declared before running (`docs/EXPLORATORY_lgbm_w30.md`, commit `9db8913`): LightGBM with windows 5, 10, 20 and 30, same split and tuning budget.

| | RMSE | Change vs LightGBM-w30 (15.884) | 95% CI of difference |
|---|---|---|---|
| LSTM | 13.167 | -17.1% | [-5.07, -0.44] |
| 1D-CNN | 13.074 | -17.7% | [-4.92, -0.70] |
| Transformer | 13.189 | -17.0% | [-5.13, -0.27] |
| Combined | 12.893 | -18.8% | [-5.20, -0.80] |

Per-seed LightGBM-w30 RMSE: 16.114, 16.027, 16.605, 15.839, 15.958. Under the rule fixed in advance, the deep advantage survives a matched-context baseline. The interval upper bounds are close to zero with only 100 test engines, so the evidence is weaker than the headline 25%. Only one extra variant was tried. A stronger tree baseline (for example with lag or slope features) may exist.

## Uncertainty

- **Split conformal (alpha 0.10):** half-width 23.28 cycles for the combined ensemble. Calibrated on 50 test engines and evaluated on the other 50, one random split. Held-out coverage 96% (combined), 92% (LSTM), 94% (CNN), 96% (Transformer). With 50 evaluation engines a coverage estimate has a standard error of about 4 points. This is a sensitivity result, not deployment coverage.
- **Ensemble spread:** in a check on pre-final predictions the spread was much smaller than the actual error, so it is not used as an uncertainty estimate. It will be re-checked on the final predictions before any claim.

## Deviations and disclosures

Details are in `PREREGISTRATION.md` (Amendment v1.2) and `docs/tag_history.md`.

1. The preregistration froze one untuned LSTM at 50 epochs. The 150-epoch schedule, the other architectures and the ensembles came in a later amendment written after results existed.
2. The original LSTM code kept its "best" checkpoint with a shallow copy, so early stopping restored last-epoch weights. Fixed, with a guard test. Earlier LSTM rows are superseded. CNN and Transformer were unaffected, and their numbers are unchanged by the fix.
3. Earlier deep-model rows carry a `-dirty` hash because trainers wrote git-tracked prediction files before logging. Prediction files are now untracked.
4. The final run script was interrupted once (Ctrl-C) during Transformer seed 45 and resumed at the same commit without rerunning any seed.
5. The LightGBM ensemble rows appear twice at `03f7f2d` (identical values).

## Not covered here

- **CWRU bearing classification:** the validation split is by window, not by source file, so file-level leakage is possible. Not reported.
- **SECOM:** an untuned logistic-regression baseline. Not reported.
- **Autoencoder anomaly score:** flags 96 of 100 test engines, and its score correlates positively with RUL, the opposite of the expected sign. Not interpreted.
- **Error by degradation stage, per-engine errors, maintenance-cost grid:** the first two were produced before the final run, and the cost grid trains its own LightGBM model and picks the lowest threshold in its grid. None are cited. The first two are regenerated from the final predictions by `experiments/error_analysis.py` before use.

## Limitations

One dataset and one operating condition (FD001), simulated data, capped target, 100 test engines, differing ensemble sizes (5 against 15), differing tuning budgets between model families, fixed split for LightGBM against per-seed splits for the deep models, and one extra baseline variant tried.

## Reproduce

Check out tag `final-v1` and run `python scripts/check_ledger.py --commit 03f7f2d`. To rerun, unzip the release's `predictions_final-v1.zip` into `predictions/`, commit so the tree is clean, then run `bash scripts/run_final.sh`. Data: `data/README.md`.

# Predictive-Maintenance Implementation Status

## Implemented model and analysis pipelines

- `LightGBM` C-MAPSS RUL baseline: implemented and evaluated at five seeds.
- `LSTM` C-MAPSS RUL: implemented and prediction scripts are available.
- `1D-CNN` C-MAPSS RUL: implemented and prediction scripts are available.
- `Transformer` C-MAPSS RUL: implemented and prediction scripts are available.
- CWRU `RandomForest`: implemented, using engineered time/FFT features.
- CWRU `1D-CNN`: implemented, using raw vibration windows.
- C-MAPSS autoencoder: implemented for reconstruction-based anomaly monitoring.
- Split-conformal prediction intervals: implemented for C-MAPSS terminal predictions.
- Deep-ensemble uncertainty: implemented. In a pre-final-run check the ensemble spread was much smaller than the actual error, so it is not used as an uncertainty estimate; only split-conformal intervals are reported.
- LightGBM SHAP attribution: implemented as an analysis pipeline.
- Maintenance-cost threshold analysis: implemented with an explicit false-negative/false-positive cost grid.
- SECOM quality classifier: implemented as an imputation, scaling, class-balancing logistic-regression baseline.

## C-MAPSS benchmark protocol

The primary target is capped RUL at 125 cycles. Evaluation uses trajectory-isolated 80/20 engine splits, fixed seeds `42, 43, 44, 45, 46`, terminal test-cycle prediction, and capped RMSE as the primary metric. The ensemble and interval scripts do not replace the per-seed model runs.

## Data-dependent status

- C-MAPSS data and prediction artifacts are present.
- Final Project 1 results (RMSE, bootstrap, conformal) are in `reports/PUBLICATION_REPORT.md` and the root README, from commit `03f7f2d`. Figures quoted here before 2026-12-01 came from pre-final runs and were removed.
- Known issue: the autoencoder flags 96 of 100 test engines, and its reconstruction error correlates positively (Spearman 0.79) with test RUL, the opposite of the expected sign. Not interpreted; excluded from the paper.
- SHAP identified `sensor_4_roll_mean_10` as the largest mean absolute LightGBM feature contribution. The top feature is 6.113488 in mean absolute SHAP value.
- The maintenance-cost grid picks the lowest grid threshold (5 cycles). That sits at the edge of the grid, which suggests an edge effect (fewer events at low thresholds) and not a real optimum. The script also trains its own LightGBM model, separate from the frozen baseline. Not cited as a result.
- CWRU and SECOM results exist in the ledger from exploratory baselines but are not part of the paper: the CWRU split is by window, not by source file, so file-level leakage is possible, and SECOM is an untuned baseline. Raw data for both is not committed.

## How to run

```bash
source .venv/bin/activate

python3 01-predictive-maintenance/src/models/tabular_baseline.py
python3 01-predictive-maintenance/src/models/train_lstm.py --seed 42
python3 01-predictive-maintenance/src/models/train_cnn.py --seed 42
python3 01-predictive-maintenance/src/models/train_transformer.py --seed 42
python3 01-predictive-maintenance/src/models/train_autoencoder.py --seed 42
python3 01-predictive-maintenance/experiments/uncertainty_conformal.py
python3 01-predictive-maintenance/experiments/explainability_and_cost.py
python3 01-predictive-maintenance/src/models/train_secom.py
```

Repeat each C-MAPSS deep-model seed for `42, 43, 44, 45, 46` before ensemble comparison.

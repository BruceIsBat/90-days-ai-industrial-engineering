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
- Deep-ensemble uncertainty: implemented for saved per-seed predictions.
- LightGBM SHAP attribution: implemented as an analysis pipeline.
- Maintenance-cost threshold analysis: implemented with an explicit false-negative/false-positive cost grid.
- SECOM quality classifier: implemented as an imputation, scaling, class-balancing logistic-regression baseline.

## C-MAPSS benchmark protocol

The primary target is capped RUL at 125 cycles. Evaluation uses trajectory-isolated 80/20 engine splits, fixed seeds `42, 43, 44, 45, 46`, terminal test-cycle prediction, and capped RMSE as the primary metric. The ensemble and interval scripts do not replace the per-seed model runs.

## Data-dependent status

- C-MAPSS data and prediction artifacts are present.
- The deep ensemble achieved 12.9781 terminal-test RMSE. Split-conformal coverage at alpha 0.10 was 96.0% with a 23.3967-cycle half-width.
- The autoencoder flagged 96 of 100 test engines and had Spearman correlation 0.7936 between reconstruction error and test RUL.
- SHAP identified `sensor_4_roll_mean_10` as the largest mean absolute LightGBM feature contribution. The top feature is 6.113488 in mean absolute SHAP value.
- The maintenance-cost grid selected a 5-cycle replacement threshold with a cost of 1.0 under the configured 10:1 false-negative-to-false-positive cost ratio.
- CWRU raw data is not present locally, so CWRU pipelines cannot produce a current result until it is downloaded into `data/raw/cwru/`.
- SECOM data is not present locally, so the SECOM pipeline cannot produce a current result until the dataset and label file are placed in `data/raw/secom/`.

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

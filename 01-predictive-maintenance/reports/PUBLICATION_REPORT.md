# Predictive Maintenance — Publication Report

## Research question

Do deep sequence models improve C-MAPSS FD001 remaining-useful-life prediction over a tuned LightGBM baseline?

## Evaluation protocol

- Dataset: NASA C-MAPSS FD001
- Primary target: RUL capped at 125 cycles
- Primary metric: capped terminal-engine RMSE
- Secondary metric: NASA asymmetric score
- Split: 80 training engines / 20 validation engines, grouped by engine
- Test set: 100 official censored test engines
- Seeds: 42, 43, 44, 45, 46
- Minimum effect: at least 5% RMSE improvement over the baseline
- Statistical test: 10,000 paired bootstrap resamples over test engines

## C-MAPSS benchmark

| Model | 5-seed ensemble RMSE | Bootstrap 95% delta CI | Relative improvement | Verdict |
|---|---:|---:|---:|---|
| LightGBM | 17.5434 | reference | reference | baseline |
| LSTM | 13.5476 | [-6.6457, -1.4439] | 22.78% | win |
| 1D-CNN | 13.0742 | [-6.8584, -2.1417] | 25.48% | win |
| Transformer | 13.1895 | [-7.0080, -1.7598] | 24.82% | win |
| Combined deep ensemble | 12.9781 | [-6.9985, -2.1545] | 26.02% | win |

The LightGBM baseline is a 5-seed ensemble. Deep-model candidates are each 5-seed prediction ensembles. The paired bootstrap resamples engines and compares candidate RMSE minus baseline RMSE.

## Uncertainty and anomaly monitoring

- Split-conformal half-width at alpha 0.10: 23.3967 cycles
- Held-out engine coverage: 96.0%
- Autoencoder validation reconstruction MSE: 0.033635
- 95th-percentile alarm threshold: 0.054325
- Test engines flagged: 96/100
- Spearman correlation between reconstruction error and test RUL: 0.7936

## Error analysis

The generated regime summary is in `01-predictive-maintenance/reports/fd001_regime_summary.csv`, and per-engine diagnostics are in `fd001_engine_error_breakdown.csv`. The deep ensemble substantially improves critical-life predictions while retaining limitations in the mid-life regime.

## CWRU fault diagnosis

- Random Forest accuracy: 1.0000
- Random Forest macro-F1: 1.0000
- 1D-CNN accuracy across seeds: 0.6392 mean
- 1D-CNN macro-F1 across seeds: 0.3462 mean

The CWRU Random Forest should not be interpreted as a robust result without stronger held-out diagnostics: file-level train/test leakage must be excluded in a subsequent audit.

## SECOM quality prediction

Five-seed balanced logistic-regression results:

- Balanced accuracy: 0.5876 mean
- Macro-F1: 0.5636 mean
- ROC-AUC: 0.6884 mean
- Average precision: 0.1870 mean

## Explainability and maintenance cost

SHAP identified `sensor_4_roll_mean_10` as the strongest mean absolute LightGBM contribution in the terminal test sample. A 10:1 false-negative-to-false-positive cost grid selected a 5-cycle intervention threshold with cost 1.0.

## Limitations

- Several ledger rows were produced before the implementation was fully committed and are marked by dirty Git hashes; exploratory rows must remain separate from final eligible evidence.
- Deep-model NASA scores have been reconciled for seeds 42–46 from the saved prediction artifacts.
- CWRU validation currently splits windows rather than full source files and needs a file- or unit-grouped split audit.
- SECOM is a baseline rather than a tuned, leakage-audited quality model.
- Conformal coverage is a split-sample sensitivity result, not independent repeated-seed coverage.

## Reproducibility commands

```bash
source .venv/bin/activate
python3 01-predictive-maintenance/src/models/tabular_baseline.py
python3 01-predictive-maintenance/experiments/log_ensemble.py
python3 01-predictive-maintenance/experiments/paired_bootstrap.py
python3 01-predictive-maintenance/experiments/uncertainty_conformal.py
python3 01-predictive-maintenance/experiments/error_analysis.py
python3 01-predictive-maintenance/experiments/explainability_and_cost.py
pytest -q
```

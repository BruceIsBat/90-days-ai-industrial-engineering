# Project 1: Remaining useful life on C-MAPSS FD001

Question: do LSTM, 1D-CNN and Transformer models beat a tuned LightGBM baseline at predicting remaining useful life, under a decision rule written before the results? Final results, deviations and limits: [`reports/PUBLICATION_REPORT.md`](reports/PUBLICATION_REPORT.md). Summary table: the root [`README.md`](../README.md).

## Layout

- `src/data/`: C-MAPSS loader and rolling features
- `src/models/`: LightGBM baseline and the LSTM, CNN and Transformer trainers
- `experiments/`: ensembles, bootstrap, conformal intervals, analyses, `diagnostics/` (the Oct 2026 constant-output investigation)
- `reports/`, `figures/`: derived reports and figures
- `predictions/`: model outputs, not tracked in git (attached to the `final-v1` release)

## Reproduce

From the repo root: `python scripts/check_ledger.py --commit 03f7f2d` verifies the audited run. `bash scripts/run_final.sh` reruns it on a clean committed tree. Data setup: [`data/README.md`](../data/README.md).

Scope: FD001 only (one operating condition), simulated data.

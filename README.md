# 90 Days of AI for Industrial & Production Engineering

> **STATUS (corrected 2026-12-26).** The baseline (17.5434), threshold (16.6662) and decision rule were committed before any deep-model result was logged. Model configurations were not. The frozen preregistration named the LSTM and the 1D-CNN, promised the neural architectures 50 Optuna trials each (never carried out for any deep model; an LSTM tuning study was run and its parameters were not used), and fixed no configuration. The fixed untuned LSTM configuration was written into the preregistration on 2026-11-18 (a17c10c), after results. The Transformer and the combined ensemble were never preregistered. No deep-model result is confirmatory; they are reported as "meets the preregistered criterion (exploratory configuration)". See Amendment v1.3 in `PREREGISTRATION.md`.

> **NO EVIDENCE, NO CLAIM.**
> Every claim in this repo comes with a receipt: a plot, a results table, a commit, or a failure shown openly.

**Author:** Ibrahim Keji Awotedu ([LinkedIn](https://linkedin.com/in/ibrahim-Awotedu) | [GitHub](https://github.com/BruceIsBat))
**Window:** Oct 3 - Dec 31, 2026 (Day 0 = Oct 2, announcement)
**Follow along:** #90DaysOfAI #NoEvidenceNoClaim

---

## The big question

**Where does AI actually beat simple baselines in industrial and production engineering, and by how much?**

## The rules

1. Every question names a **baseline** and a **metric** before any experiment runs.
2. A win is defined **before** I see results.
3. Results are averaged over **3-5 seeds**. A single run proves nothing.
4. If a model does not beat the baseline, I publish that too.
5. New ideas go in the backlog, not into the current phase.

## The three projects

### Project 1: Predictive Maintenance (planned Oct 18 - Nov 11; audited final run Nov 30)
- **Question:** Do deep learning models (LSTM, CNN, Transformer) predict machine failure better than a tuned gradient-boosting model?
- **Data:** NASA C-MAPSS turbofan engines
- **Baseline:** Tuned gradient boosting
- **Metric:** RMSE and the NASA asymmetric score, averaged over 5 seeds
- **Win:** Deep ensemble RMSE <= 5% below the baseline (<= 16.6662) and the paired engine-bootstrap 95% CI of the difference excludes 0 (see `PREREGISTRATION.md`)
- **Loss:** The ensemble RMSE is not below the baseline (>= 17.5434). Anything in between is inconclusive (see `PREREGISTRATION.md`)

### Project 2: Physics-Informed ML (Nov 12 - Dec 6)
- **Question:** When does adding physics to a model help: small data, noisy data, or predictions outside the training range?
- **Data:** A manufacturing process I model (tool wear, heat, or degradation)
- **Baseline:** The same model without physics
- **Metric:** Error at 10%, 25%, 50%, 100% of the data, plus error on out-of-range inputs
- **Win:** Physics model is clearly better in at least one condition
- **Loss:** It is no better anywhere (still reported)

### Project 3: Scheduling (Dec 7 - Dec 23)
- **Question:** Can a reinforcement learning scheduler beat standard dispatch rules and a solver, and does failure prediction improve the schedule?
- **Data:** Standard job-shop benchmark instances plus my own simulator
- **Baseline:** Dispatch rules (SPT, MWKR, FIFO) and OR-Tools
- **Metric:** Makespan and tardiness
- **Win:** RL beats the rules on unseen instances, or failure prediction reduces delays
- **Loss:** RL only wins on instances like its training set

## Plan

| Phase | Dates | Theme |
|---|---|---|
| 1. Foundations and Data | Oct 3 - Oct 17 | Show Me the Data |
| 2. Predictive Maintenance and Quality | Oct 18 - Nov 11 | Prove It Works |
| 3. Physics-Informed ML | Nov 12 - Dec 6 | Physics Doesn't Lie |
| 4. Scheduling and Decisions | Dec 7 - Dec 23 | Beat the Rule |
| 5. Consolidate and Publish | Dec 24 - Dec 31 | Case Closed |

Day-by-day plan: see [`90-days-ai-tracker.md`](90-days-ai-tracker.md).

## Results so far

| Project | Baseline | Best model | Metric | Seeds | Verdict |
|---|---|---|---|---|---|
| 1. Predictive Maintenance | LightGBM, 17.5434 RMSE | LSTM 5-seed ensemble, 13.167 RMSE | Capped RMSE (RUL 125), FD001 | 42-46 | Win (95% CI of difference [-7.03, -1.74]) |
| 2. Physics-Informed ML | - | - | - | - | Paused after a warm-up (1-D heat-equation PINN); design not frozen |
| 3. Scheduling | - | - | - | - | Not started |

Raw run logs: [`results.csv`](results.csv) (seed, config, metric for every run).

**Project 1 detail** (final run: commit `03f7f2d`, tag `final-v1`, audited by `scripts/check_ledger.py`; FD001 only; baseline RMSE 17.5434):

| Model | Per-seed RMSE (mean +/- std) | 5-seed ensemble RMSE | 95% CI of RMSE difference | Status |
|---|---|---|---|---|
| LSTM | 13.52 +/- 0.23 | 13.167 | [-7.03, -1.74] | meets criterion (exploratory configuration) |
| 1D-CNN | 13.82 +/- 0.67 | 13.074 | [-6.86, -2.14] | meets criterion (exploratory configuration) |
| Transformer | 13.53 +/- 0.68 | 13.189 | [-7.01, -1.76] | meets criterion (exploratory configuration) |
| Combined (15 models) | - | 12.893 | [-7.11, -2.18] | meets criterion (exploratory configuration) |

As of 2026-12-01, 355 of the 439 rows in `results.csv` carry a `-dirty` commit hash. Those, and every other row before the final run, are exploratory history, not evidence. The evidence is the clean rows at commit `03f7f2d` plus the frozen LightGBM baseline. See `PREREGISTRATION.md` (Amendment v1.2) for deviations and `docs/tag_history.md` for the audit trail.

**Exploratory baseline check** (declared before running, `docs/EXPLORATORY_lgbm_w30.md`): LightGBM given the same 30-cycle rolling context scores 15.884 RMSE. The deep ensembles remain 17-19% better, with bootstrap intervals whose upper bounds are between -0.27 and -0.80. This check does not change the preregistered verdicts.

**Reproducing Project 1:** release [`final-v1`](https://github.com/BruceIsBat/90-days-ai-industrial-engineering/releases/tag/final-v1) holds the prediction files (`predictions_final-v1.zip`, no longer tracked in git). To verify the numbers without retraining, check out tag `final-v1` and run `python scripts/check_ledger.py --commit 03f7f2d`. To rerun everything, unzip the predictions into `01-predictive-maintenance/predictions/`, commit any changes so the tree is clean, then run `bash scripts/run_final.sh`.

## Repo structure

```
.
├── README.md
├── PREREGISTRATION.md     # decision rules and amendments
├── 90-days-ai-tracker.md
├── results.csv            # append-only run ledger
├── backlog.md
├── common/                # seeds, splits, metrics, run logger
├── data/                  # notes and checksums (no raw data committed)
├── docs/                  # protocol, audit trail, exploratory-check notes
├── scripts/               # final run script, ledger audit
├── tests/
├── 01-predictive-maintenance/
├── 02-physics-informed-ml/
└── 03-scheduling/
```

## Datasets

- NASA C-MAPSS turbofan engine degradation simulation
- CWRU Bearing Data Center
- SECOM semiconductor manufacturing data (UCI)

Source, license and citation for each dataset are in `data/README.md`. C-MAPSS is the only dataset behind the Project 1 results. CWRU and SECOM were explored as baselines and are excluded from the paper (see `01-predictive-maintenance/reports/PUBLICATION_REPORT.md`).

## Challenge my results

Think a baseline is weak? Think a gain is just noise? **Open an issue.** Public pushback is welcome and will be answered in the open.

## Reproducibility

Experiments use fixed seeds, pinned requirements (`requirements.txt`) and run scripts (`scripts/run_final.sh` for Project 1). If you cannot reproduce a result, that is a bug. Please report it.

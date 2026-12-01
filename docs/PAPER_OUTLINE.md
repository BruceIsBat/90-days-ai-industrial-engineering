# Paper outline (arXiv preprint, ~6-8 pages)

Working title: *An evidence-first comparison of deep sequence models and tuned gradient boosting for turbofan RUL prediction (C-MAPSS FD001)*

Claim (narrow): on FD001, with a preregistered decision rule, 5 seeds and paired engine bootstrap, do deep models beat a tuned LightGBM baseline by >= 5% RMSE? Answer: whatever `scripts/check_ledger.py` reports.

| Section | Content | Source artifact |
|---|---|---|
| Abstract | write last | - |
| 1 Introduction | RUL, why baselines matter, contribution = protocol + audit trail | - |
| 2 Related work | C-MAPSS origin + a few deep-RUL papers (verify every citation yourself) | Google Scholar |
| 3 Data and protocol | FD001, cap 125, 80/20 engine-grouped split, terminal test cycle, RMSE + NASA score | `data/README.md`, `docs/evaluation_protocol.md` |
| 4 Methods | LightGBM (50 Optuna trials/seed), LSTM/CNN/Transformer configs, seeds 42-46, ensembles | `PREREGISTRATION.md`, trainers |
| 5 Results | main table (mean +/- std over seeds, ensemble RMSE, bootstrap CI, verdict); error by life stage; conformal | `final_per_seed.csv`, `fd001_regime_summary.csv`, bootstrap rows |
| 6 Deviations and disclosures | checkpoint bug, dirty-hash cause, amendment timing, exploratory vs confirmatory | Amendment v1.2, `docs/tag_history.md` |
| 7 Limitations | one dataset/condition; capped target; ensemble size differs (5 vs 15 models); tuning budgets differ; conformal calibrated on 50 test engines, one split, so it is a sensitivity result not deployment coverage | - |
| 8 Reproducibility | tag `final-v1` (commit 03f7f2d), `run_final.sh`, `check_ledger.py`, GitHub release https://github.com/BruceIsBat/90-days-ai-industrial-engineering/releases/tag/final-v1, Zenodo DOI (add when minted) | release |

Cut from the paper: CWRU (file-level leakage), SECOM (untuned baseline), autoencoder (96/100 flagged; error rises with RUL, sign unexplained). Mention at most one sentence under future work.

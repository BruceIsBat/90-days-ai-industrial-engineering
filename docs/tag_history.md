# Tag history and execution disclosures (started 2026-10-20, updated through 2026-12-01)

## Tag
`prereg-v1` points at 2653e91, which holds the stale rule (baseline
19.4891, target 18.5146). The corrected rule (baseline 17.5434, target
16.6662) is in c03885f (the first commit to contain it in PREREGISTRATION.md). Decision: add `prereg-v1.1`
on the finished prereg; the pushed tag is not rewritten.

## Ledger rows (results.csv line numbers)
- Line 2, 2026-10-09, 37413d2-dirty: LightGBM seed 42, 19.489.
- Line 3 (2026-10-10, `131254c`): LightGBM seed 42. The metric column reads `RMSE`, but per my notes at the time it was computed against uncapped ground truth. The hash was clean, but model files were untracked (`??`), bypassing the git-dirty guard. Does not count.
- Lines 4-21, 2026-10-10, 131254c-dirty: LightGBM seeds 42-46.
- Lines 52-53, 2026-10-19, c03885f-dirty: LightGBM 5-seed ensemble
  (capped RMSE 17.5434, NASA 856.05). No uncapped ensemble row yet.
- Line 54, 2026-10-20 06:00, 4041aef-dirty: LSTM seed 42, capped RMSE
  40.4543. Exploratory; behaviour not yet understood.
  - Output was the constant 79.9896 for all 100 test engines (std 0.0000).
    The saved predictions were later overwritten, so these numbers exist
    only here.
  - Equals no label mean computed: 86.83 (rows), 87.45 (train split),
    81.48 (sequence windows), 74.45 (test).
  - Mask is not passed to the model (verified). Not the cause of the
    constant test output: test windows are unpadded (min length 31, L=30).
- Line 55, 2026-10-20 18:28, 4041aef-dirty: LSTM seed 42 with targets
  scaled y/125, predictions rescaled to cycles. Capped RMSE 13.9735,
  NASA 389.50 (terminal only, not in the ledger). Predictions: std 40.16,
  range 7.7-122.1, n=100. Exploratory, one seed, not comparable to the
  5-seed ensemble.
  - Rows 54 and 55 have the same hash and identical params; the scaling
    is not recorded in the row. They differ only by timestamp.
  - Target scaling is the likely cause of the earlier constant output
    (hypothesis, no controlled rerun).

## Eligibility
Rows marked -dirty do not count toward the win/loss decision. No deep-model
row counts until a clean-tree run after prereg-v1.1.

## 2026-11-30: why deep-model rows were dirty, and the final run

- Cause: the trainers wrote tracked `predictions/*.npy` files before calling `log_experiment`, so `get_git_commit_hash()` saw modified tracked files and appended `-dirty`. Commit messages saying "clean-tree" for deep models were wrong: the ledger hashes show `-dirty` for every LSTM, CNN, Transformer, ensemble and bootstrap row.
- Fix: untracked `predictions/*.npy` (`git rm --cached`, added to `.gitignore`). Final predictions are archived in the release, not in git.
- Also found: LSTM checkpoint restore used a shallow `state_dict().copy()` (see PREREGISTRATION.md, Amendment v1.2). Fixed, with a guard test.
- Final run: tag `final-v1` at commit 03f7f2d (the fix commit is c813e04; this line originally named c813e04 and was corrected 2026-12-01), produced by `scripts/run_final.sh`, audited by `scripts/check_ledger.py`.
- Eligibility: only rows with that exact clean hash count. All earlier rows stay in `results.csv` as exploratory history and are not deleted.
- Run record: `run_final.sh` was interrupted (Ctrl-C) during Transformer seed 45; the remaining runs, ensembles, conformal and bootstrap were run at the same commit with no seed rerun. Log: `logs/final_run_03f7f2d.log`. `scripts/check_ledger.py --commit 03f7f2d` printed OK.

## 2026-12-01: later entries
- Exploratory baseline check: LightGBM with rolling windows (5, 10, 20, 30). Declared in `docs/EXPLORATORY_lgbm_w30.md` before running; script and declaration committed at 9db8913, result committed at 168b150. All rows at 9db8913 are clean. It does not change the preregistered verdicts.
- Duplicate rows: the LightGBM ensemble RMSE and NASA rows appear twice at 03f7f2d (identical values). `scripts/check_ledger.py` verifies existence, not uniqueness.
- Superseded derived reports: `reports/PUBLICATION_REPORT.md` and the derived CSVs written before the final run (summary, regime, engine-error, calibration) quoted pre-final-run numbers (for example LSTM ensemble 13.5476 and combined 12.9781, against 13.1670 and 12.8931 in the final run). The CNN and Transformer numbers were unchanged, consistent with the checkpoint bug affecting only the LSTM. The report was rewritten from the final ledger and the stale CSVs were removed; they are regenerated from the final predictions by the scripts that produce them.

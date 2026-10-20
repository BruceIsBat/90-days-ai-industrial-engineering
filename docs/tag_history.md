# Tag history and execution disclosures (2026-10-20)

## Tag
`prereg-v1` points at 2653e91. That commit holds the stale rule
(baseline 19.4891, target 18.5146). The corrected rule (baseline 17.5434,
target 16.6662) is in 8868379 / c03885f / 4041aef. Decision: add
`prereg-v1.1` on the finished prereg; do not rewrite the pushed tag.

## Ledger rows run before the tag was correct (results.csv line numbers)
- Line 2, 2026-10-09, 37413d2-dirty: LightGBM seed 42, 19.489.
- Line 3, 2026-10-10, 131254c (clean): LightGBM seed 42, 19.4891,
  50-trial Optuna run. Source of the stale baseline.
- Lines 4-21, 2026-10-10, 131254c-dirty: LightGBM seeds 42-46.
- Lines 52-53, 2026-10-19, c03885f-dirty: LightGBM 5-seed ensemble
  (capped RMSE 17.5434, NASA 856.05). No uncapped ensemble row yet.
- Line 54, 2026-10-20, 4041aef-dirty: LSTM seed 42, test capped RMSE
  40.4543. Exploratory; behaviour not yet understood.
  - Output is the constant 79.9896 for all 100 test engines.
  - Equals no label mean computed: 86.83 (rows), 87.45 (train split),
    81.48 (sequence windows), 74.45 (test).
  - Mask is not passed to the model (verified). Not the cause of the
    constant test output: test windows are unpadded (min test length 31, L=30).

## Eligibility
Rows marked -dirty do not count toward the win/loss decision.
No deep-model row counts until a clean-tree run after prereg-v1.1.

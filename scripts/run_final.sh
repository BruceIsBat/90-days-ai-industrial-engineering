#!/usr/bin/env bash
# Final Project 1 evidence run. Must be executed on a CLEAN, COMMITTED tree.
# Every ledger row it writes carries the same clean commit hash.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source .venv/bin/activate

# Same rule as common/run_logger.py: tracked changes (except results.csv) = dirty.
if [ -n "$(git status --porcelain --untracked-files=no -- . ':(exclude)results.csv')" ]; then
  echo "ABORT: tracked files have uncommitted changes. Commit first, then rerun." >&2
  exit 1
fi
COMMIT=$(git rev-parse --short HEAD)
echo "=== Final run at commit $COMMIT ==="

PM=01-predictive-maintenance

# 1. LightGBM is NOT retrained: its frozen 5-seed predictions are reused.
#    This only re-logs the ensemble row from a clean tree.
python $PM/experiments/log_ensemble.py

# 2. Deep models: 3 architectures x 5 seeds. Test is evaluated once, at the end of each run.
for seed in 42 43 44 45 46; do
  for model in lstm cnn transformer; do
    python $PM/src/models/train_${model}.py \
      --seed "$seed" --epochs 150 --batch_size 256 --lr 1e-3 --window_size 30
  done
done

# 3. Ensembles + conformal, then the paired bootstrap verdicts
python $PM/experiments/uncertainty_conformal.py
python $PM/experiments/paired_bootstrap.py

# 4. Audit the ledger for this commit (fails loudly if anything is off)
python scripts/check_ledger.py --commit "$COMMIT" \
  --out $PM/reports/final_per_seed.csv

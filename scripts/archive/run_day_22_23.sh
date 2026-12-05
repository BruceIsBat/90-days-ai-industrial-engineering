#!/usr/bin/env bash
# ARCHIVED: ran the LSTM before the checkpoint fix (PREREGISTRATION.md, Amendment v1.2). Superseded by scripts/run_final.sh.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
source .venv/bin/activate

python 01-predictive-maintenance/src/models/train_transformer.py --seed 42 --epochs 150 --batch_size 256 --lr 1e-3 --window_size 30
python 01-predictive-maintenance/src/models/train_lstm.py --seed 42 --epochs 150 --batch_size 256 --lr 1e-3 --window_size 30
python 01-predictive-maintenance/src/models/train_cnn.py --seed 42 --epochs 150 --batch_size 256 --lr 1e-3 --window_size 30

#!/usr/bin/env bash
set -euo pipefail

cd /home/keji/90-days-ai-industrial-engineering
source .venv/bin/activate

python 01-predictive-maintenance/src/models/train_transformer.py --seed 42 --epochs 150 --batch_size 256 --lr 1e-3 --window_size 30
python 01-predictive-maintenance/src/models/train_lstm.py --seed 42 --epochs 150 --batch_size 256 --lr 1e-3 --window_size 30
python 01-predictive-maintenance/src/models/train_cnn.py --seed 42 --epochs 150 --batch_size 256 --lr 1e-3 --window_size 30

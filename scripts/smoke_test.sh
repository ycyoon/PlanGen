#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
rm -rf data/smoke runs/smoke
python scripts/build_corpus.py --source easy --out-dir data/smoke/easy --num-docs 96 --seed 11 --blocks-per-doc 12 --block-size 16
python scripts/build_corpus.py --source harder --out-dir data/smoke/harder --num-docs 96 --seed 12 --refresh-rate 0.0 --local-window 32
python scripts/run_experiment.py --data-dir data/smoke/easy --out-dir runs/smoke/easy_diagnostic --mode diagnostic --seed 11 --lightweight
python scripts/run_experiment.py --data-dir data/smoke/easy --out-dir runs/smoke/easy_previous --mode previous_block --seed 11 --lightweight
python scripts/run_experiment.py --data-dir data/smoke/harder --out-dir runs/smoke/harder --mode harder --seed 12
python scripts/run_refresh_sweep.py --out-dir runs/smoke/refresh_sweep --levels 0.75,0.0 --num-docs 64 --seed 13
python scripts/check_outputs.py
tail -n 40 runs/smoke/easy_diagnostic/summary.json

#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 1
test "$1" -ge 0
cd "$(dirname "$0")/.."
bash scripts/run_nonlearning_baseline.sh "$1"
bash scripts/run_main_experiment.sh "$1"
bash scripts/run_gnn_experiment.sh "$1"
bash scripts/run_abaltion.sh "$1"
bash scripts/run_history_length.sh "$1"
bash scripts/run_source_convergence_synthetic.sh "$1"
bash scripts/run_source_convergence_real.sh "$1"
bash scripts/run_checkpoint_eval_main.sh "$1"
bash scripts/run_checkpoint_eval_ablation_history.sh "$1"

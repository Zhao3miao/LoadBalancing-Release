#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 1
test "$1" -ge 0
cd "$(dirname "$0")/.."
python3 eval_static.py --results_dir "../results/experiments/synthetic/fixed_cio/seed_$1/data_independent" --scenario_name BS1_right_BS2_loiter_BS3_left --seed "$1"
python3 eval_static.py --results_dir "../results/experiments/synthetic/fixed_cio/seed_$1/data_independent" --scenario_name BS1_right_BS2_right_BS3_left --seed "$1"
python3 eval_static.py --results_dir "../results/experiments/synthetic/fixed_cio/seed_$1/data_independent" --scenario_name BS1_right_BS3_left --seed "$1"
python3 eval_static.py --env real --results_dir "../results/experiments/real/fixed_cio/seed_$1/data_independent" --scenario_name BS1_right_BS2_loiter_BS3_left --seed "$1"
python3 eval_static.py --env real --results_dir "../results/experiments/real/fixed_cio/seed_$1/data_independent" --scenario_name BS1_right_BS2_right_BS3_left --seed "$1"
python3 eval_static.py --env real --results_dir "../results/experiments/real/fixed_cio/seed_$1/data_independent" --scenario_name BS1_right_BS3_left --seed "$1"
python3 eval_random.py --results_dir "../results/experiments/synthetic/random_action/seed_$1/data_independent" --scenario_name BS1_right_BS2_loiter_BS3_left --seed "$1"
python3 eval_random.py --results_dir "../results/experiments/synthetic/random_action/seed_$1/data_independent" --scenario_name BS1_right_BS2_right_BS3_left --seed "$1"
python3 eval_random.py --results_dir "../results/experiments/synthetic/random_action/seed_$1/data_independent" --scenario_name BS1_right_BS3_left --seed "$1"
python3 eval_random.py --env real --results_dir "../results/experiments/real/random_action/seed_$1/data_independent" --scenario_name BS1_right_BS2_loiter_BS3_left --seed "$1"
python3 eval_random.py --env real --results_dir "../results/experiments/real/random_action/seed_$1/data_independent" --scenario_name BS1_right_BS2_right_BS3_left --seed "$1"
python3 eval_random.py --env real --results_dir "../results/experiments/real/random_action/seed_$1/data_independent" --scenario_name BS1_right_BS3_left --seed "$1"
python3 eval_greedy.py --results_dir "../results/experiments/synthetic/greedy/seed_$1/data_independent" --scenario_name BS1_right_BS2_loiter_BS3_left --seed "$1"
python3 eval_greedy.py --results_dir "../results/experiments/synthetic/greedy/seed_$1/data_independent" --scenario_name BS1_right_BS2_right_BS3_left --seed "$1"
python3 eval_greedy.py --results_dir "../results/experiments/synthetic/greedy/seed_$1/data_independent" --scenario_name BS1_right_BS3_left --seed "$1"
python3 eval_greedy.py --env real --results_dir "../results/experiments/real/greedy/seed_$1/data_independent" --scenario_name BS1_right_BS2_loiter_BS3_left --seed "$1"
python3 eval_greedy.py --env real --results_dir "../results/experiments/real/greedy/seed_$1/data_independent" --scenario_name BS1_right_BS2_right_BS3_left --seed "$1"
python3 eval_greedy.py --env real --results_dir "../results/experiments/real/greedy/seed_$1/data_independent" --scenario_name BS1_right_BS3_left --seed "$1"

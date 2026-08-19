#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 1
test "$1" -ge 0
cd "$(dirname "$0")/.."
python3 train_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac_h2/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1" --history_len 2
python3 eval_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac_h2/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left --history_len 2
python3 train_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac_h2/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1" --history_len 2
python3 eval_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac_h2/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left --history_len 2
python3 train_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac_h2/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1" --history_len 2
python3 eval_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac_h2/seed_$1/target20" --scenario_name BS1_right_BS3_left --history_len 2
python3 train_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac_h2/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1" --history_len 2
python3 eval_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac_h2/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left --history_len 2
python3 train_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac_h2/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1" --history_len 2
python3 eval_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac_h2/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left --history_len 2
python3 train_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac_h2/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1" --history_len 2
python3 eval_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac_h2/seed_$1/target20" --scenario_name BS1_right_BS3_left --history_len 2
python3 train_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac_h5/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1" --history_len 5
python3 eval_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac_h5/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left --history_len 5
python3 train_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac_h5/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1" --history_len 5
python3 eval_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac_h5/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left --history_len 5
python3 train_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac_h5/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1" --history_len 5
python3 eval_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac_h5/seed_$1/target20" --scenario_name BS1_right_BS3_left --history_len 5
python3 train_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac_h5/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1" --history_len 5
python3 eval_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac_h5/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left --history_len 5
python3 train_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac_h5/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1" --history_len 5
python3 eval_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac_h5/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left --history_len 5
python3 train_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac_h5/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1" --history_len 5
python3 eval_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac_h5/seed_$1/target20" --scenario_name BS1_right_BS3_left --history_len 5
python3 train_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac_h10/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1" --history_len 10
python3 eval_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac_h10/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left --history_len 10
python3 train_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac_h10/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1" --history_len 10
python3 eval_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac_h10/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left --history_len 10
python3 train_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac_h10/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1" --history_len 10
python3 eval_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac_h10/seed_$1/target20" --scenario_name BS1_right_BS3_left --history_len 10
python3 train_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac_h10/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1" --history_len 10
python3 eval_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac_h10/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left --history_len 10
python3 train_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac_h10/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1" --history_len 10
python3 eval_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac_h10/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left --history_len 10
python3 train_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac_h10/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1" --history_len 10
python3 eval_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac_h10/seed_$1/target20" --scenario_name BS1_right_BS3_left --history_len 10

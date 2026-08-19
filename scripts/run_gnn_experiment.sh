#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 1
test "$1" -ge 0
cd "$(dirname "$0")/.."
python3 train_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/target20" --scenario_name BS1_right_BS3_left
python3 train_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/target20" --scenario_name BS1_right_BS3_left

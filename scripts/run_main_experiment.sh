#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 1
test "$1" -ge 0
cd "$(dirname "$0")/.."
python3 train_mlp_sac_offline.py --results_dir "../results/experiments/synthetic/mlp_sac/seed_$1/source" --test_scenario source --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_mlp_sac_offline.py --results_dir "../results/experiments/synthetic/mlp_sac/seed_$1/source" --scenario_name BS1_right_BS2_loiter_BS3_left --model_scenario_name source
python3 eval_mlp_sac_offline.py --results_dir "../results/experiments/synthetic/mlp_sac/seed_$1/source" --scenario_name BS1_right_BS2_right_BS3_left --model_scenario_name source
python3 eval_mlp_sac_offline.py --results_dir "../results/experiments/synthetic/mlp_sac/seed_$1/source" --scenario_name BS1_right_BS3_left --model_scenario_name source
python3 train_mlp_sac_offline.py --results_dir "../results/experiments/synthetic/mlp_sac/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_mlp_sac_offline.py --results_dir "../results/experiments/synthetic/mlp_sac/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_mlp_sac_offline.py --results_dir "../results/experiments/synthetic/mlp_sac/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_mlp_sac_offline.py --results_dir "../results/experiments/synthetic/mlp_sac/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_mlp_sac_offline.py --results_dir "../results/experiments/synthetic/mlp_sac/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_mlp_sac_offline.py --results_dir "../results/experiments/synthetic/mlp_sac/seed_$1/target20" --scenario_name BS1_right_BS3_left
python3 train_mlp_sac_offline.py --results_dir "../results/experiments/synthetic/mlp_sac/seed_$1/target100" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_mlp_sac_offline.py --results_dir "../results/experiments/synthetic/mlp_sac/seed_$1/target100" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_mlp_sac_offline.py --results_dir "../results/experiments/synthetic/mlp_sac/seed_$1/target100" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_mlp_sac_offline.py --results_dir "../results/experiments/synthetic/mlp_sac/seed_$1/target100" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_mlp_sac_offline.py --results_dir "../results/experiments/synthetic/mlp_sac/seed_$1/target100" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_mlp_sac_offline.py --results_dir "../results/experiments/synthetic/mlp_sac/seed_$1/target100" --scenario_name BS1_right_BS3_left
python3 train_mlp_sac_offline.py --env real --results_dir "../results/experiments/real/mlp_sac/seed_$1/source" --test_scenario source --offline_data_root results/real/offline_data --seed "$1"
python3 eval_mlp_sac_offline.py --env real --results_dir "../results/experiments/real/mlp_sac/seed_$1/source" --scenario_name BS1_right_BS2_loiter_BS3_left --model_scenario_name source
python3 eval_mlp_sac_offline.py --env real --results_dir "../results/experiments/real/mlp_sac/seed_$1/source" --scenario_name BS1_right_BS2_right_BS3_left --model_scenario_name source
python3 eval_mlp_sac_offline.py --env real --results_dir "../results/experiments/real/mlp_sac/seed_$1/source" --scenario_name BS1_right_BS3_left --model_scenario_name source
python3 train_mlp_sac_offline.py --env real --results_dir "../results/experiments/real/mlp_sac/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_mlp_sac_offline.py --env real --results_dir "../results/experiments/real/mlp_sac/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_mlp_sac_offline.py --env real --results_dir "../results/experiments/real/mlp_sac/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_mlp_sac_offline.py --env real --results_dir "../results/experiments/real/mlp_sac/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_mlp_sac_offline.py --env real --results_dir "../results/experiments/real/mlp_sac/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_mlp_sac_offline.py --env real --results_dir "../results/experiments/real/mlp_sac/seed_$1/target20" --scenario_name BS1_right_BS3_left
python3 train_mlp_sac_offline.py --env real --results_dir "../results/experiments/real/mlp_sac/seed_$1/target100" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_mlp_sac_offline.py --env real --results_dir "../results/experiments/real/mlp_sac/seed_$1/target100" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_mlp_sac_offline.py --env real --results_dir "../results/experiments/real/mlp_sac/seed_$1/target100" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_mlp_sac_offline.py --env real --results_dir "../results/experiments/real/mlp_sac/seed_$1/target100" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_mlp_sac_offline.py --env real --results_dir "../results/experiments/real/mlp_sac/seed_$1/target100" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_mlp_sac_offline.py --env real --results_dir "../results/experiments/real/mlp_sac/seed_$1/target100" --scenario_name BS1_right_BS3_left
python3 train_gru_history_sac_offline.py --results_dir "../results/experiments/synthetic/gru_sac/seed_$1/source" --test_scenario source --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_gru_history_sac_offline.py --results_dir "../results/experiments/synthetic/gru_sac/seed_$1/source" --scenario_name BS1_right_BS2_loiter_BS3_left --model_scenario_name source
python3 eval_gru_history_sac_offline.py --results_dir "../results/experiments/synthetic/gru_sac/seed_$1/source" --scenario_name BS1_right_BS2_right_BS3_left --model_scenario_name source
python3 eval_gru_history_sac_offline.py --results_dir "../results/experiments/synthetic/gru_sac/seed_$1/source" --scenario_name BS1_right_BS3_left --model_scenario_name source
python3 train_gru_history_sac_offline.py --results_dir "../results/experiments/synthetic/gru_sac/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_gru_history_sac_offline.py --results_dir "../results/experiments/synthetic/gru_sac/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_gru_history_sac_offline.py --results_dir "../results/experiments/synthetic/gru_sac/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_gru_history_sac_offline.py --results_dir "../results/experiments/synthetic/gru_sac/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_gru_history_sac_offline.py --results_dir "../results/experiments/synthetic/gru_sac/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_gru_history_sac_offline.py --results_dir "../results/experiments/synthetic/gru_sac/seed_$1/target20" --scenario_name BS1_right_BS3_left
python3 train_gru_history_sac_offline.py --results_dir "../results/experiments/synthetic/gru_sac/seed_$1/target100" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_gru_history_sac_offline.py --results_dir "../results/experiments/synthetic/gru_sac/seed_$1/target100" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_gru_history_sac_offline.py --results_dir "../results/experiments/synthetic/gru_sac/seed_$1/target100" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_gru_history_sac_offline.py --results_dir "../results/experiments/synthetic/gru_sac/seed_$1/target100" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_gru_history_sac_offline.py --results_dir "../results/experiments/synthetic/gru_sac/seed_$1/target100" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_gru_history_sac_offline.py --results_dir "../results/experiments/synthetic/gru_sac/seed_$1/target100" --scenario_name BS1_right_BS3_left
python3 train_gru_history_sac_offline.py --env real --results_dir "../results/experiments/real/gru_sac/seed_$1/source" --test_scenario source --offline_data_root results/real/offline_data --seed "$1"
python3 eval_gru_history_sac_offline.py --env real --results_dir "../results/experiments/real/gru_sac/seed_$1/source" --scenario_name BS1_right_BS2_loiter_BS3_left --model_scenario_name source
python3 eval_gru_history_sac_offline.py --env real --results_dir "../results/experiments/real/gru_sac/seed_$1/source" --scenario_name BS1_right_BS2_right_BS3_left --model_scenario_name source
python3 eval_gru_history_sac_offline.py --env real --results_dir "../results/experiments/real/gru_sac/seed_$1/source" --scenario_name BS1_right_BS3_left --model_scenario_name source
python3 train_gru_history_sac_offline.py --env real --results_dir "../results/experiments/real/gru_sac/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_gru_history_sac_offline.py --env real --results_dir "../results/experiments/real/gru_sac/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_gru_history_sac_offline.py --env real --results_dir "../results/experiments/real/gru_sac/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_gru_history_sac_offline.py --env real --results_dir "../results/experiments/real/gru_sac/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_gru_history_sac_offline.py --env real --results_dir "../results/experiments/real/gru_sac/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_gru_history_sac_offline.py --env real --results_dir "../results/experiments/real/gru_sac/seed_$1/target20" --scenario_name BS1_right_BS3_left
python3 train_gru_history_sac_offline.py --env real --results_dir "../results/experiments/real/gru_sac/seed_$1/target100" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_gru_history_sac_offline.py --env real --results_dir "../results/experiments/real/gru_sac/seed_$1/target100" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_gru_history_sac_offline.py --env real --results_dir "../results/experiments/real/gru_sac/seed_$1/target100" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_gru_history_sac_offline.py --env real --results_dir "../results/experiments/real/gru_sac/seed_$1/target100" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_gru_history_sac_offline.py --env real --results_dir "../results/experiments/real/gru_sac/seed_$1/target100" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_gru_history_sac_offline.py --env real --results_dir "../results/experiments/real/gru_sac/seed_$1/target100" --scenario_name BS1_right_BS3_left
python3 train_transformer_sac_offline.py --results_dir "../results/experiments/synthetic/transformer_sac/seed_$1/source" --test_scenario source --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_transformer_sac_offline.py --results_dir "../results/experiments/synthetic/transformer_sac/seed_$1/source" --scenario_name BS1_right_BS2_loiter_BS3_left --model_scenario_name source
python3 eval_transformer_sac_offline.py --results_dir "../results/experiments/synthetic/transformer_sac/seed_$1/source" --scenario_name BS1_right_BS2_right_BS3_left --model_scenario_name source
python3 eval_transformer_sac_offline.py --results_dir "../results/experiments/synthetic/transformer_sac/seed_$1/source" --scenario_name BS1_right_BS3_left --model_scenario_name source
python3 train_transformer_sac_offline.py --results_dir "../results/experiments/synthetic/transformer_sac/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_transformer_sac_offline.py --results_dir "../results/experiments/synthetic/transformer_sac/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_transformer_sac_offline.py --results_dir "../results/experiments/synthetic/transformer_sac/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_transformer_sac_offline.py --results_dir "../results/experiments/synthetic/transformer_sac/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_transformer_sac_offline.py --results_dir "../results/experiments/synthetic/transformer_sac/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_transformer_sac_offline.py --results_dir "../results/experiments/synthetic/transformer_sac/seed_$1/target20" --scenario_name BS1_right_BS3_left
python3 train_transformer_sac_offline.py --results_dir "../results/experiments/synthetic/transformer_sac/seed_$1/target100" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_transformer_sac_offline.py --results_dir "../results/experiments/synthetic/transformer_sac/seed_$1/target100" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_transformer_sac_offline.py --results_dir "../results/experiments/synthetic/transformer_sac/seed_$1/target100" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_transformer_sac_offline.py --results_dir "../results/experiments/synthetic/transformer_sac/seed_$1/target100" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_transformer_sac_offline.py --results_dir "../results/experiments/synthetic/transformer_sac/seed_$1/target100" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_transformer_sac_offline.py --results_dir "../results/experiments/synthetic/transformer_sac/seed_$1/target100" --scenario_name BS1_right_BS3_left
python3 train_transformer_sac_offline.py --env real --results_dir "../results/experiments/real/transformer_sac/seed_$1/source" --test_scenario source --offline_data_root results/real/offline_data --seed "$1"
python3 eval_transformer_sac_offline.py --env real --results_dir "../results/experiments/real/transformer_sac/seed_$1/source" --scenario_name BS1_right_BS2_loiter_BS3_left --model_scenario_name source
python3 eval_transformer_sac_offline.py --env real --results_dir "../results/experiments/real/transformer_sac/seed_$1/source" --scenario_name BS1_right_BS2_right_BS3_left --model_scenario_name source
python3 eval_transformer_sac_offline.py --env real --results_dir "../results/experiments/real/transformer_sac/seed_$1/source" --scenario_name BS1_right_BS3_left --model_scenario_name source
python3 train_transformer_sac_offline.py --env real --results_dir "../results/experiments/real/transformer_sac/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_transformer_sac_offline.py --env real --results_dir "../results/experiments/real/transformer_sac/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_transformer_sac_offline.py --env real --results_dir "../results/experiments/real/transformer_sac/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_transformer_sac_offline.py --env real --results_dir "../results/experiments/real/transformer_sac/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_transformer_sac_offline.py --env real --results_dir "../results/experiments/real/transformer_sac/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_transformer_sac_offline.py --env real --results_dir "../results/experiments/real/transformer_sac/seed_$1/target20" --scenario_name BS1_right_BS3_left
python3 train_transformer_sac_offline.py --env real --results_dir "../results/experiments/real/transformer_sac/seed_$1/target100" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_transformer_sac_offline.py --env real --results_dir "../results/experiments/real/transformer_sac/seed_$1/target100" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_transformer_sac_offline.py --env real --results_dir "../results/experiments/real/transformer_sac/seed_$1/target100" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_transformer_sac_offline.py --env real --results_dir "../results/experiments/real/transformer_sac/seed_$1/target100" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_transformer_sac_offline.py --env real --results_dir "../results/experiments/real/transformer_sac/seed_$1/target100" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_transformer_sac_offline.py --env real --results_dir "../results/experiments/real/transformer_sac/seed_$1/target100" --scenario_name BS1_right_BS3_left
python3 train_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/source" --test_scenario source --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/source" --scenario_name BS1_right_BS2_loiter_BS3_left --model_scenario_name source
python3 eval_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/source" --scenario_name BS1_right_BS2_right_BS3_left --model_scenario_name source
python3 eval_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/source" --scenario_name BS1_right_BS3_left --model_scenario_name source
python3 train_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/target20" --scenario_name BS1_right_BS3_left
python3 train_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/target100" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/target100" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/target100" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/target100" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/target100" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_bipartite_gnn_sac_offline.py --results_dir "../results/experiments/synthetic/bipartite_gnn_sac/seed_$1/target100" --scenario_name BS1_right_BS3_left
python3 train_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/source" --test_scenario source --offline_data_root results/real/offline_data --seed "$1"
python3 eval_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/source" --scenario_name BS1_right_BS2_loiter_BS3_left --model_scenario_name source
python3 eval_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/source" --scenario_name BS1_right_BS2_right_BS3_left --model_scenario_name source
python3 eval_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/source" --scenario_name BS1_right_BS3_left --model_scenario_name source
python3 train_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/target20" --scenario_name BS1_right_BS3_left
python3 train_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/target100" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/target100" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/target100" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/target100" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/target100" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_bipartite_gnn_sac_offline.py --env real --results_dir "../results/experiments/real/bipartite_gnn_sac/seed_$1/target100" --scenario_name BS1_right_BS3_left
python3 train_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac/seed_$1/source" --test_scenario source --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac/seed_$1/source" --scenario_name BS1_right_BS2_loiter_BS3_left --model_scenario_name source
python3 eval_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac/seed_$1/source" --scenario_name BS1_right_BS2_right_BS3_left --model_scenario_name source
python3 eval_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac/seed_$1/source" --scenario_name BS1_right_BS3_left --model_scenario_name source
python3 train_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac/seed_$1/target20" --scenario_name BS1_right_BS3_left
python3 train_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac/seed_$1/target100" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac/seed_$1/target100" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac/seed_$1/target100" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac/seed_$1/target100" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac/seed_$1/target100" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac/seed_$1/target100" --scenario_name BS1_right_BS3_left
python3 train_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac/seed_$1/source" --test_scenario source --offline_data_root results/real/offline_data --seed "$1"
python3 eval_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac/seed_$1/source" --scenario_name BS1_right_BS2_loiter_BS3_left --model_scenario_name source
python3 eval_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac/seed_$1/source" --scenario_name BS1_right_BS2_right_BS3_left --model_scenario_name source
python3 eval_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac/seed_$1/source" --scenario_name BS1_right_BS3_left --model_scenario_name source
python3 train_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac/seed_$1/target20" --scenario_name BS1_right_BS3_left
python3 train_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac/seed_$1/target100" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac/seed_$1/target100" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac/seed_$1/target100" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac/seed_$1/target100" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac/seed_$1/target100" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac/seed_$1/target100" --scenario_name BS1_right_BS3_left
python3 train_cql_offline.py --results_dir "../results/experiments/synthetic/cql/seed_$1/source" --test_scenario source --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_cql_offline.py --results_dir "../results/experiments/synthetic/cql/seed_$1/source" --scenario_name BS1_right_BS2_loiter_BS3_left --model_scenario_name source
python3 eval_cql_offline.py --results_dir "../results/experiments/synthetic/cql/seed_$1/source" --scenario_name BS1_right_BS2_right_BS3_left --model_scenario_name source
python3 eval_cql_offline.py --results_dir "../results/experiments/synthetic/cql/seed_$1/source" --scenario_name BS1_right_BS3_left --model_scenario_name source
python3 train_cql_offline.py --results_dir "../results/experiments/synthetic/cql/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_cql_offline.py --results_dir "../results/experiments/synthetic/cql/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_cql_offline.py --results_dir "../results/experiments/synthetic/cql/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_cql_offline.py --results_dir "../results/experiments/synthetic/cql/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_cql_offline.py --results_dir "../results/experiments/synthetic/cql/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_cql_offline.py --results_dir "../results/experiments/synthetic/cql/seed_$1/target20" --scenario_name BS1_right_BS3_left
python3 train_cql_offline.py --results_dir "../results/experiments/synthetic/cql/seed_$1/target100" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_cql_offline.py --results_dir "../results/experiments/synthetic/cql/seed_$1/target100" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_cql_offline.py --results_dir "../results/experiments/synthetic/cql/seed_$1/target100" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_cql_offline.py --results_dir "../results/experiments/synthetic/cql/seed_$1/target100" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_cql_offline.py --results_dir "../results/experiments/synthetic/cql/seed_$1/target100" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_cql_offline.py --results_dir "../results/experiments/synthetic/cql/seed_$1/target100" --scenario_name BS1_right_BS3_left
python3 train_cql_offline.py --env real --results_dir "../results/experiments/real/cql/seed_$1/source" --test_scenario source --offline_data_root results/real/offline_data --seed "$1"
python3 eval_cql_offline.py --env real --results_dir "../results/experiments/real/cql/seed_$1/source" --scenario_name BS1_right_BS2_loiter_BS3_left --model_scenario_name source
python3 eval_cql_offline.py --env real --results_dir "../results/experiments/real/cql/seed_$1/source" --scenario_name BS1_right_BS2_right_BS3_left --model_scenario_name source
python3 eval_cql_offline.py --env real --results_dir "../results/experiments/real/cql/seed_$1/source" --scenario_name BS1_right_BS3_left --model_scenario_name source
python3 train_cql_offline.py --env real --results_dir "../results/experiments/real/cql/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_cql_offline.py --env real --results_dir "../results/experiments/real/cql/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_cql_offline.py --env real --results_dir "../results/experiments/real/cql/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_cql_offline.py --env real --results_dir "../results/experiments/real/cql/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_cql_offline.py --env real --results_dir "../results/experiments/real/cql/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_cql_offline.py --env real --results_dir "../results/experiments/real/cql/seed_$1/target20" --scenario_name BS1_right_BS3_left
python3 train_cql_offline.py --env real --results_dir "../results/experiments/real/cql/seed_$1/target100" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_cql_offline.py --env real --results_dir "../results/experiments/real/cql/seed_$1/target100" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_cql_offline.py --env real --results_dir "../results/experiments/real/cql/seed_$1/target100" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_cql_offline.py --env real --results_dir "../results/experiments/real/cql/seed_$1/target100" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_cql_offline.py --env real --results_dir "../results/experiments/real/cql/seed_$1/target100" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_cql_offline.py --env real --results_dir "../results/experiments/real/cql/seed_$1/target100" --scenario_name BS1_right_BS3_left
python3 train_td3bc_offline.py --results_dir "../results/experiments/synthetic/td3bc/seed_$1/source" --test_scenario source --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_td3bc_offline.py --results_dir "../results/experiments/synthetic/td3bc/seed_$1/source" --scenario_name BS1_right_BS2_loiter_BS3_left --model_scenario_name source
python3 eval_td3bc_offline.py --results_dir "../results/experiments/synthetic/td3bc/seed_$1/source" --scenario_name BS1_right_BS2_right_BS3_left --model_scenario_name source
python3 eval_td3bc_offline.py --results_dir "../results/experiments/synthetic/td3bc/seed_$1/source" --scenario_name BS1_right_BS3_left --model_scenario_name source
python3 train_td3bc_offline.py --results_dir "../results/experiments/synthetic/td3bc/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_td3bc_offline.py --results_dir "../results/experiments/synthetic/td3bc/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_td3bc_offline.py --results_dir "../results/experiments/synthetic/td3bc/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_td3bc_offline.py --results_dir "../results/experiments/synthetic/td3bc/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_td3bc_offline.py --results_dir "../results/experiments/synthetic/td3bc/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_target20_data --seed "$1"
python3 eval_td3bc_offline.py --results_dir "../results/experiments/synthetic/td3bc/seed_$1/target20" --scenario_name BS1_right_BS3_left
python3 train_td3bc_offline.py --results_dir "../results/experiments/synthetic/td3bc/seed_$1/target100" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_td3bc_offline.py --results_dir "../results/experiments/synthetic/td3bc/seed_$1/target100" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_td3bc_offline.py --results_dir "../results/experiments/synthetic/td3bc/seed_$1/target100" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_td3bc_offline.py --results_dir "../results/experiments/synthetic/td3bc/seed_$1/target100" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_td3bc_offline.py --results_dir "../results/experiments/synthetic/td3bc/seed_$1/target100" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/synthetic/prb50_offline_data --seed "$1"
python3 eval_td3bc_offline.py --results_dir "../results/experiments/synthetic/td3bc/seed_$1/target100" --scenario_name BS1_right_BS3_left
python3 train_td3bc_offline.py --env real --results_dir "../results/experiments/real/td3bc/seed_$1/source" --test_scenario source --offline_data_root results/real/offline_data --seed "$1"
python3 eval_td3bc_offline.py --env real --results_dir "../results/experiments/real/td3bc/seed_$1/source" --scenario_name BS1_right_BS2_loiter_BS3_left --model_scenario_name source
python3 eval_td3bc_offline.py --env real --results_dir "../results/experiments/real/td3bc/seed_$1/source" --scenario_name BS1_right_BS2_right_BS3_left --model_scenario_name source
python3 eval_td3bc_offline.py --env real --results_dir "../results/experiments/real/td3bc/seed_$1/source" --scenario_name BS1_right_BS3_left --model_scenario_name source
python3 train_td3bc_offline.py --env real --results_dir "../results/experiments/real/td3bc/seed_$1/target20" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_td3bc_offline.py --env real --results_dir "../results/experiments/real/td3bc/seed_$1/target20" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_td3bc_offline.py --env real --results_dir "../results/experiments/real/td3bc/seed_$1/target20" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_td3bc_offline.py --env real --results_dir "../results/experiments/real/td3bc/seed_$1/target20" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_td3bc_offline.py --env real --results_dir "../results/experiments/real/td3bc/seed_$1/target20" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/real/target20_data --seed "$1"
python3 eval_td3bc_offline.py --env real --results_dir "../results/experiments/real/td3bc/seed_$1/target20" --scenario_name BS1_right_BS3_left
python3 train_td3bc_offline.py --env real --results_dir "../results/experiments/real/td3bc/seed_$1/target100" --test_scenario BS1_right_BS2_loiter_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_td3bc_offline.py --env real --results_dir "../results/experiments/real/td3bc/seed_$1/target100" --scenario_name BS1_right_BS2_loiter_BS3_left
python3 train_td3bc_offline.py --env real --results_dir "../results/experiments/real/td3bc/seed_$1/target100" --test_scenario BS1_right_BS2_right_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_td3bc_offline.py --env real --results_dir "../results/experiments/real/td3bc/seed_$1/target100" --scenario_name BS1_right_BS2_right_BS3_left
python3 train_td3bc_offline.py --env real --results_dir "../results/experiments/real/td3bc/seed_$1/target100" --test_scenario BS1_right_BS3_left --ratio 1 1 --offline_data_root results/real/offline_data --seed "$1"
python3 eval_td3bc_offline.py --env real --results_dir "../results/experiments/real/td3bc/seed_$1/target100" --scenario_name BS1_right_BS3_left

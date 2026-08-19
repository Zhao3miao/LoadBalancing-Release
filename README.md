# Physical Structure-Guided Offline Reinforcement Learning for Data-Scarce Mobility Load Balancing

> **⚠️ Disclaimer**:  
> 1. This project and its corresponding paper have not yet undergone peer review.  The code is provided for research purposes only. Please do __NOT__ download or use this repo.  
> 2. The content of this repo may be modified, added, or removed depending on the review status.  
> 3. The results generated in this repo do not represent the final results presented in the paper, as some content requires manual processing. 

## 📖 Project Overview

This repository implements Physical **Structure-Guided Soft Actor-Critic (SG-SAC)**, an offline reinforcement learning method for **Mobility Load Balancing (MLB)** with limited target-environment data.

MLB adjusts cell individual offsets (CIOs) to redistribute users among base stations as mobility patterns change. Offline RL learns this control policy from historical measurements without online exploration, but effective generalization requires the policy to use the high-dimensional user-set, temporal, and directed-link structures of MLB observations.

SG-SAC aligns policy learning with these structures through three components:
1.  **Permutation-Invariant Observation Encoding**: Encodes current RSRP measurements, CIO configurations, and serving-cell associations across the unordered user set.
2.  **Mobility Context Encoding**: Extracts population-level and directed-link-specific contexts from recent user trajectories.
3.  **Link-Conditioned Policy Modulation**: Uses mobility contexts to adapt the current-observation policy for each directed CIO control link.

The repository evaluates SG-SAC in synthetic and realistic map-based scenarios under source-only, limited-target, and full-target data protocols. It includes MLP-SAC, GRU-SAC, Transformer SAC, Bipartite-GNN SAC, CQL, and TD3+BC, together with structural ablations, history-length studies, and convergence experiments.

## 🖼️ Visualizations

The following animations show SG-SAC controlling CIO-based load balancing in the realistic OpenStreetMap-based and synthetic environments.

<p align="center">
  <strong>Realistic Map-Based Scenario (OSM)</strong><br>
  <img src="plot/real_animation.gif" width="80%" alt="Realistic Scenario Animation">
</p>

<p align="center">
  <strong>Synthetic Scenario</strong><br>
  <img src="plot/synthetic_animation.gif" width="80%" alt="Synthetic Scenario Animation">
</p>

## 🛠️ Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Zhao3miao/LoadBalancing-Release.git
    cd LoadBalancing-Release
    ```

2.  **Create and activate the Conda environment:**
    ```bash
    conda create -n sg_sac python=3.7
    conda activate sg_sac
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## 🚀 Quick Start & Reproduction

### 1. View Existing Results
*   **Download Results**: Download the complete experimental results (approximately 17 GB) from [Hugging Face](https://huggingface.co/buckets/Zhao3miao/LoadBalancing).
*   **Main Results**: Run `python summarize_results.py` to generate the aggregated CSV and Markdown tables from evaluation files under `results/`.
*   **Visualizations**: Run `python plot/render.py` to reproduce the SG-SAC animations from trained checkpoints.

### 2. Reproduce Experiments

The experiment configuration is recorded in `configs/final_experiment.yaml`. Every shell driver accepts one positional seed; the paper uses seeds 42, 233, and 666.

#### Step 1: Data Generation (Optional)
> **Note**: Scenario YAML files are included in the repository. Regenerate them only when new mobility realizations are required. Offline datasets must be collected and prepared for each experiment seed before training.

```bash
# Generate scenario configurations
python synthetic_scenarios/generate_scenario.py
python real_scenarios/generate_scenarios.py

# Collect 64 trajectories per environment for seed 42
python synthetic_scenarios/collect_offline_data.py --output_root results/synthetic/prb50_offline_data --seed 42 --seed_subdir --num_trajectories 64 --trajectory_subdir
python real_scenarios/collect_offline_data.py --output_root results/real/offline_data --seed 42 --seed_subdir --num_trajectories 64 --trajectory_subdir

# Materialize the fixed 20% target-support datasets
python prepare_offline_data.py --mode fixed --source_root results/synthetic/prb50_offline_data --output_root results/synthetic/prb50_target20_data --seed 42 --train_scenarios BS1_right_BS2_right BS2_left_BS3_left --test_scenarios BS1_right_BS2_loiter_BS3_left BS1_right_BS2_right_BS3_left BS1_right_BS3_left
python prepare_offline_data.py --mode fixed --source_root results/real/offline_data --output_root results/real/target20_data --seed 42 --train_scenarios BS1_right_BS2_right BS2_left_BS3_left --test_scenarios BS1_right_BS2_loiter_BS3_left BS1_right_BS2_right_BS3_left BS1_right_BS3_left
```

#### Step 2: Training
Train SG-SAC and the learning baselines across the source-only, limited-target, and full-target protocols.
*   Use `scripts/run_main_experiment.sh` for SG-SAC and the non-graph learning baselines, `scripts/run_gnn_experiment.sh` for Bipartite-GNN SAC, or `scripts/run_experiment.sh` for the complete baseline, main, ablation, history-length, convergence, and checkpoint suite.

```bash
# Main experiments for the three paper seeds
bash scripts/run_main_experiment.sh 42
bash scripts/run_main_experiment.sh 233
bash scripts/run_main_experiment.sh 666
```

#### Step 3: Evaluation

```bash
# Evaluate a synthetic SG-SAC checkpoint
python eval_structured_sac_offline.py --results_dir "../results/experiments/synthetic/structured_sac/seed_42/target20" --scenario_name BS1_right_BS2_right_BS3_left

# Evaluate a realistic map-based SG-SAC checkpoint
python eval_structured_sac_offline.py --env real --results_dir "../results/experiments/real/structured_sac/seed_42/target20" --scenario_name BS1_right_BS2_right_BS3_left
```

#### Step 4: Aggregate Results
Aggregate the evaluation JSON files into CSV and Markdown summaries.

```bash
python summarize_results.py
```

## 📄 License and Contributing

This project uses multiple open-source components.
*   **Code**: Released under the license specified in [LICENSE](LICENSE).
*   **Data**: Scenario data is generated based on OpenStreetMap (ODbL).

By submitting code, you agree that your contributions will be released under the same license as the project.

## 🔗 Citation

If you use this project in your research, please cite:

```bibtex
TODO
```

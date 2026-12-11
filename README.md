# Physical Structure-Guided Offline Reinforcement Learning for Data-Scarce Mobility Load Balancing

## 📖 Project Overview

This repository implements **Structure-Guided Soft Actor-Critic (SG-SAC)**, an offline reinforcement learning method for **Mobility Load Balancing (MLB)** with limited interaction data.

MLB adjusts Cell Individual Offsets (CIOs) to redistribute users among base stations as users move. SG-SAC uses the physical structure of MLB to guide policy and value learning from offline trajectories.

SG-SAC has three components.

1. The **Shared Physical Structure-Guided Response Module** forecasts next-step Reference Signal Received Power (RSRP) from recent measurements and predicts user associations and cell-load changes for a proposed CIO action.
2. The **Directed-Link Actor with Structure-Guided Modulation** proposes CIO increments from a permutation-invariant encoding of the current user set and network state, then modulates them using the predicted response.
3. The **Load-Transfer Critics** estimate discounted action values from cell loads and directed-link responses.

The main experiments train on source-domain trajectories and evaluate on held-out synthetic and realistic map-based scenarios. The repository includes learning baselines, rule-based controllers, planning comparisons, ablations, and a separate target-domain fine-tuning study.

## 🖼️ Visualizations

The animations show the seed-42 SG-SAC policy after 10,000 training updates in Target E, configuration 0. 

<p align="center">
  <strong>Realistic Map-Based Scenario (OSM)</strong><br>
  <img src="plot/real_animation.gif" width="80%" alt="Realistic Scenario Animation">
</p>

<p align="center">
  <strong>Synthetic Scenario</strong><br>
  <img src="plot/synthetic_animation.gif" width="80%" alt="Synthetic Scenario Animation">
</p>

## 🛠️ Installation

1.  **Clone the repository.**
    ```bash
    git clone https://github.com/Zhao3miao/LoadBalancing-Release.git
    cd LoadBalancing-Release
    ```

2.  **Create and activate the Conda environment.**
    ```bash
    conda create -n sg_sac python=3.9
    conda activate sg_sac
    ```

3.  **Install dependencies.**
    ```bash
    pip install -r requirements.txt
    ```

## 🚀 Quick Start & Reproduction

### 1. View Existing Results

Download the experiment archive from [Hugging Face](https://huggingface.co/buckets/Zhao3miao/LoadBalancing). Place the `scenarios/`, `offline_data/`, and `results/` folders at the repository root.

- Use Step 4 below to aggregate the archived evaluation results.
- Run `python -m plot.render` from the repository root to regenerate the two SG-SAC animations in `plot/`.

### 2. Reproduce Experiments

The experiment configuration is recorded in [configs/sg_sac_2mbps.yaml](configs/sg_sac_2mbps.yaml). The five experiment seeds are 42, 233, 666, 888, and 999.

#### Step 1. Data Generation (Optional)

Use the archived YAMLs and offline trajectories to reproduce the experiments. The following command collects one Rule-Expert trajectory per source configuration from the archived YAMLs and writes the regenerated data to a separate directory.

```bash
python -m scripts.collect_rule_behavior_datasets --output-root offline_data/cfg300_rebuilt
```

#### Step 2. Training

Run the experiment driver once per seed. The following command runs the main comparisons, ablations, history-length study, source-data study, behavior-policy study, and service-quality experiments for seed 42.

```bash
python -m scripts.run_sg_sac_2mbps --seed 42 \
  --groups main ablations history_sweep source_scaling behavior_policy throughput \
  --output-root results/reproduction
```

Add `--plan-only` to list the runs, or use `python -m train --help` to train an individual method. The target-domain study uses `scripts.finetune` to continue training from source checkpoints. Run `python -m scripts.finetune --help` for the budget and target-scenario options.

#### Step 3. Evaluation

```bash
python -m eval --checkpoint results/main/synthetic_gm/sg_sac/seed_42/checkpoint_step_10000.pt \
  --device cuda --output results/reproduction/eval_synthetic.json
python -m eval --checkpoint results/main/real/sg_sac/seed_42/checkpoint_step_10000.pt \
  --device cuda --output results/reproduction/eval_real.json
```

#### Step 4. Aggregate Results

Export seed-level and aggregate CSVs from the evaluation JSON files. Set `--results-root results/reproduction` to summarize a new batch of runs.

```bash
python -m summarize_results --results-root results --output-dir results/reproduction_tables
python -m plot.paper_convergence --summary results/reproduction_tables/summary.csv \
  --figure main --output plot/main_convergence.pdf
```

## 📄 License and Contributing

- The main project code is released under the MIT License. See [LICENSE](LICENSE) for component licenses.
- The realistic map-based scenarios use OpenStreetMap data under the Open Database License (ODbL).

## 🔗 Citation

TODO

"""Run one seed of the paper's offline learning experiments."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

from common.rule_mlb import LoadProportionalMLB, NoisyBehaviorPolicy, ThresholdStepMLB
from data.dataset import save_json
from data.evaluator import evaluate_actions, load_eval_cases
from models.components import ACTIONS
from scripts.collect_rule_behavior_datasets import POLICY_PRESETS, make_stable_seed


PROJECT = Path(__file__).resolve().parents[1]
SPEC = PROJECT / "configs/sg_sac_2mbps.yaml"
GROUPS = ("main", "ablations", "history_sweep", "source_scaling", "behavior_policy", "throughput")
CAPACITY_DATASETS = {
    (50, False): "cfg300",
    (50, True): "cfg50_tp",
    (75, False): "cfg50_75prb",
    (75, True): "75_penalty",
    (100, False): "100_original",
    (100, True): "100_penalty",
}


def build_jobs(spec, groups, ablation=None):
    methods = spec["methods"]["main_learned"]
    primary = spec["data"]["primary_policy"]
    standard = spec["training"]["configs_per_source"]
    history = spec["training"]["history"]
    prbs = spec["environment"]["total_prbs"]
    seen = set()
    for group in groups:
        for env in spec["environment"]["scenario_sets"]:
            main = Path("main") / env
            if group == "main":
                jobs = [(main / name, name, job, standard, primary, prbs, False, None)
                        for name, job in methods.items()]
            elif group == "ablations":
                variants = spec["methods"]["ablations"]
                jobs = [(Path(group) / env / name, name, job, standard, primary, prbs, False, None)
                        for name, job in variants.items() if ablation in (None, name)]
            elif group == "history_sweep":
                jobs = [(Path(group) / f"h{h}" / env / "sg_sac", "sg_sac",
                         dict(method="sg_sac", history=h), standard, primary, prbs, False,
                         main / "sg_sac" if h == history else None)
                        for h in spec["training"]["history_sweep"]]
            elif group == "source_scaling":
                jobs = [(Path(group) / f"cfg{n}" / env / name, name, methods[name], n, primary,
                         prbs, False, main / name if n == standard else None)
                        for n in (10, 30, 50) for name in ("set_sac", "set_bc", "set_iql", "sg_sac")]
            elif group == "behavior_policy":
                jobs = [(Path(group) / policy / env / name, name, job, standard, policy, prbs,
                         False, main / name if policy == primary else None)
                        for policy in spec["data"]["policies"] for name, job in methods.items()]
            else:
                jobs = []
                for n, penalty in CAPACITY_DATASETS:
                    root = Path(group) / f"{n}_{'penalty' if penalty else 'original'}" / env
                    original = main if n == prbs else Path(group) / f"{n}_original" / env
                    for name, job in methods.items():
                        reference = original / name if ((n == prbs and not penalty) or
                                                        (penalty and name == "set_bc")) else None
                        jobs.append((root / name, name, job, standard, primary, n, penalty, reference))
            for path, label, job, cfg, policy, capacity, penalty, reference in jobs:
                if reference is not None and reference not in seen:
                    seen.add(reference)
                    yield reference, env, job, cfg, policy, capacity, False, None
                if path not in seen:
                    seen.add(path)
                    yield path, env, job, cfg, policy, capacity, penalty, reference


def training_command(output, archive, env, job, configs, policy, prbs, penalty, seed, spec):
    train = spec["training"]
    mdp = spec["environment"]
    reward_type = "structured_mlb_tp" if penalty else mdp["reward_type"]
    shortfall_weight = 1 if penalty else mdp["shortfall_weight"]
    collection = archive / "offline_data" / CAPACITY_DATASETS[prbs, penalty] / policy / env
    data_root = collection / "offline_data"
    archive_count = spec["data"]["configs_per_source"] if (prbs, penalty) == (50, False) else 50
    for source in spec["data"]["sources"]:
        path = data_root / source / f"seed_{spec['data']['seed']}" / f"configs_{archive_count}/data.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = collection / "collection_manifest.json"
    if manifest.is_file():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if (saved["policy"], saved["env"], saved["seed"], saved["configs"]) != (
                policy, env, spec["data"]["seed"], archive_count):
            raise ValueError(f"Unexpected data collection: {collection}")
        expected_mdp = {key: mdp[key] for key in (
            "action_mode", "delta_scale", "prb_bandwidth", "user_demand_bps", "load_weight", "handover_weight"
        )}
        expected_mdp.update(total_prbs=prbs, reward_type=reward_type, shortfall_weight=shortfall_weight)
        for key, value in expected_mdp.items():
            if saved["mdp"].get(key) != value:
                raise ValueError(f"Unexpected {key} in {manifest}: {saved['mdp'].get(key)!r}; expected {value!r}")
    command = [
        sys.executable, "-u", "-m", "train", "--method", job["method"],
        "--env", "synthetic" if env == "synthetic_gm" else env,
        "--data-root", str(data_root), "--scenario-root", str(archive / "scenarios/target" / env),
        "--output", str(output), "--configs", str(configs), "--seed", str(seed),
        "--data-seed", str(spec["data"]["seed"]), "--history", str(job.get("history", train["history"])),
        "--steps", str(train["steps"]), "--eval-every", str(train["eval_every"]),
        "--test-configs-per-scene", str(spec["evaluation"]["configs_per_target"]),
        "--actor-lr", str(train["actor_lr"]), "--actor-wd", str(train["actor_weight_decay"]),
        "--critic-lr", str(train["critic_lr"]), "--alpha", str(train["sac_alpha"]),
        "--user_demand_bps", str(mdp["user_demand_bps"]), "--total_prbs", str(prbs),
        "--reward_type", reward_type,
        "--load_weight", str(mdp["load_weight"]), "--handover_weight", str(mdp["handover_weight"]),
        "--shortfall_weight", str(shortfall_weight),
    ]
    if job["method"] == "sg_sac":
        sg = spec["sg_sac"]
        command.extend(("--sym-penalty", str(sg["sym_penalty"]), "--aux-lr", str(sg["auxiliary_lr"]),
                        "--modulation-dropout", str(job.get("modulation_dropout", sg["modulation_dropout"]))))
        command.extend(job.get("flags", ()))
    return command


def behavior_decision(method, env, cases, seed):
    if method == "static":
        return lambda _state, _raw, loads: np.zeros((len(loads), ACTIONS), dtype=np.float32)
    seeds = [make_stable_seed(seed, "evaluation", method, env, scene, name) for scene, name, _ in cases]
    preset = POLICY_PRESETS[method]
    if preset["kind"] == "random":
        generators = [np.random.default_rng(value) for value in seeds]
        return lambda _state, _raw, _loads: np.stack([
            rng.uniform(-1.0, 1.0, size=ACTIONS).astype(np.float32) for rng in generators])
    if preset["kind"] == "proportional":
        controller = LoadProportionalMLB(preset["gain"], preset["deadband"])
    else:
        controller = ThresholdStepMLB(preset["step_size"], preset["deadband"])
    agents = [NoisyBehaviorPolicy(controller, preset["noise_std"], value) for value in seeds]
    return lambda _state, _raw, loads: np.stack([agent.act(load) for agent, load in zip(agents, loads)])


def evaluate_controllers(out, archive, spec, env, seed, groups):
    if "main" not in groups and "behavior_policy" not in groups:
        return
    cases = load_eval_cases(env, scenario_root=archive / "scenarios/target" / env,
                            test_configs_per_scene=spec["evaluation"]["configs_per_target"])
    primary = spec["data"]["primary_policy"]
    plans = []
    folder = out / "main" / env / "controllers"
    plans.append((primary, folder / primary / f"seed_{seed}" / f"{primary}.json"))
    if seed == spec["training"]["seeds"][0]:
        plans.append(("static", folder / "static.json"))
    if "behavior_policy" in groups:
        plans.extend((policy, out / "behavior_policy" / policy / env / "controllers" /
                      f"seed_{seed}" / f"{policy}.json")
                     for policy in spec["data"]["policies"] if policy != primary)
    for method, output in plans:
        if not output.is_file():
            metrics = evaluate_actions(behavior_decision(method, env, cases, seed), cases, env)
            save_json(output, dict(method=method, environment=env, seed=seed, metrics=metrics))


def main():
    spec = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=spec["training"]["seeds"], required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, default=Path("."))
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--groups", nargs="+", choices=GROUPS)
    select.add_argument("--ablation", choices=spec["methods"]["ablations"])
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    groups = ("ablations",) if args.ablation else tuple(dict.fromkeys(
        args.groups or ("main", "ablations", "history_sweep")))
    archive, out = args.archive_root.resolve(), args.output_root.resolve()
    input_dirs = (archive / "scenarios", archive / "offline_data")
    if out in (archive, archive / "results") or any(folder == out or folder in out.parents for folder in input_dirs):
        parser.error("Use a separate output directory")
    seed_dir = f"seed_{args.seed}"
    for path, env, job, configs, policy, prbs, penalty, reference in build_jobs(spec, groups, args.ablation):
        print(f"{path}/{seed_dir}" + (f" -> {reference}/{seed_dir}" if reference else ""), flush=True)
        if args.plan_only:
            continue
        output = out / path / seed_dir
        if reference:
            save_json(output / "reference.json", dict(path_from_results_root=str(reference / seed_dir)))
        elif not (output / "complete.json").is_file():
            command = training_command(output, archive, env, job, configs, policy, prbs, penalty, args.seed, spec)
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.with_suffix(".log").open("w", encoding="utf-8") as log:
                subprocess.run(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not args.plan_only:
        for env in spec["environment"]["scenario_sets"]:
            evaluate_controllers(out, archive, spec, env, args.seed, groups)


if __name__ == "__main__":
    main()

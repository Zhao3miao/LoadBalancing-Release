"""Continue offline training from source checkpoints and evaluate on held-out trajectories."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from algorithms import TRAINERS
from common.artifact_paths import artifact_path
from data.dataset import TARGET_FAMILIES, load_training_data, prepare_physics, replay_histories, save_json
from data.evaluator import _env_class, evaluate_model, load_eval_cases
from models.checkpoint import load_checkpoint
from models.components import DEFAULT_HYSTERESIS, EPISODE_STEPS, RADIO


METHODS = ("sg_sac", "set_bc", "set_iql", "set_sac", "set_awac", "set_cql", "set_td3bc")
ENVIRONMENTS = ("real", "synthetic_gm")
SEEDS = (42, 233, 666, 888, 999)
FINE_TUNE_STEPS = (100, 300, 500)


def verify_evaluation(report, cases):
    assert [(ep["scene"], ep["config"]) for ep in report["episodes"]] == [
        (name, config) for name, config, _ in cases
    ]


def evaluate_target(model, cases, family, env, mean, std, device, history):
    # Preserve the archived CUDA batch shape and case ordering.
    report = evaluate_model(model, cases, env, mean, std, device, history=history)
    verify_evaluation(report, cases)
    if family is None:
        return report
    episodes = [ep for ep in report["episodes"] if ep["scene"] == family]
    return dict(mean_cost=float(np.mean([ep["cost"] for ep in episodes])), episodes=episodes)


def finetune(method, budget, out, *, archive, env, seed, family, device):
    torch.set_num_threads(1)
    mode = "target" if budget else "source"
    checkpoint = archive / "results/main" / env / method / f"seed_{seed}/checkpoint_step_10000.pt"
    model, source_mean, source_std, meta = load_checkpoint(checkpoint, device=device)
    assert meta["method"] == method
    assert meta["env"] == ("synthetic" if env == "synthetic_gm" else env)
    assert (meta["configs"], meta["seed"], meta["history"], meta["steps"]) == (50, seed, 5, 10000)
    assert meta["reward_type"] == "structured_mlb" and meta["user_demand_bps"] == 2_000_000
    assert meta.get("total_prbs", 50) == 50
    if method == "sg_sac":
        assert not meta["flat_actor"] and not meta["flat_assoc"] and not meta["one_step"]

    cases = load_eval_cases(
        env, scenario_root=archive / "scenarios/target" / env,
        test_configs_per_scene=meta["test_configs_per_scene"],
        total_prbs=meta.get("total_prbs", 50), user_demand_bps=meta["user_demand_bps"],
        reward_type=meta["reward_type"], load_weight=meta["load_weight"],
        handover_weight=meta["handover_weight"], shortfall_weight=meta.get("shortfall_weight"),
    )
    target_cases = cases if family is None else [case for case in cases if case[0] == family]
    assert len(cases) == 30 and len(target_cases) == (30 if family is None else 10)

    data, mean, std, files = load_training_data(
        archive / f"offline_data/cfg300/rule_expert/{env}/offline_data", meta["configs"], device,
        data_seed=meta["data_seed"], target_data_root=archive / f"offline_data/target_cfg300/rule_expert/{env}/offline_data",
        target_families=[family], target_configs=budget,
        normalization=(source_mean, source_std),
    )
    if [Path(p).parts[-4:] for p in files[:2]] != [Path(p).parts[-4:] for p in meta["files"]]:
        raise ValueError("Source datasets differ from the checkpoint protocol")
    source_rows = 2 * meta["configs"] * EPISODE_STEPS
    assert len(data["raw"]) == source_rows + budget * EPISODE_STEPS
    if budget:
        train_radio = data["raw"][source_rows::EPISODE_STEPS, :RADIO].cpu().numpy()
        test_radio = np.stack([
            _env_class(env)(deepcopy(config)).reset()[0][:RADIO] for _, _, config in target_cases
        ])
        if np.any((train_radio[:, None] == test_radio[None]).all(axis=-1)):
            raise ValueError("A target training trajectory matches a test initial RSRP frame")
    if mode == "target":
        data = {name: tensor[source_rows:] for name, tensor in data.items()}
        files = files[2:]

    checkpoints = FINE_TUNE_STEPS
    args = argparse.Namespace(**meta)
    args.method = method
    args.hysteresis = DEFAULT_HYSTERESIS
    args.evaluation_steps = set(checkpoints)
    args.steps = checkpoints[-1]
    batches = torch.as_tensor(
        np.random.default_rng(seed).integers(len(data["raw"]), size=(args.steps, meta["batch_size"])),
        device=device,
    )
    manifest = dict(
        method=method, mode=mode, target_budget=budget, seed=seed, env=env, scenario=family,
        source_checkpoint=artifact_path(checkpoint) or artifact_path(checkpoint, root=archive),
        files=[artifact_path(path) or artifact_path(path, root=archive) for path in files],
        training_rows=len(data["raw"]), steps=args.steps, evaluation_steps=list(checkpoints),
        normalization="source_checkpoint",
        optimizer="fresh", device=str(device), hyperparameters=meta,
    )
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "manifest.json", manifest)

    if mode == "source":
        original = json.loads(checkpoint.with_name("evaluation_step_10000.json").read_text())["reports"]["actor"]
        archived = [ep for ep in original["episodes"] if family is None or ep["scene"] == family]
        base = evaluate_target(model, cases, family, env, mean, std, device, meta["history"])
        verify_evaluation(base, target_cases)
        verify_evaluation(dict(episodes=archived), target_cases)
        archived_max_cost_diff = max(abs(a["cost"] - b["cost"]) for a, b in zip(archived, base["episodes"]))
        save_json(out / "evaluation_step_0.json", dict(
            step=0, reports={"actor": base}, archived_max_cost_diff=archived_max_cost_diff,
        ))
        print(f"BASE {method} {base['mean_cost']:.6f}", flush=True)

    evaluation_and_save_s = 0.0
    start = perf_counter()

    def on_progress(step, losses, trained_model, audit, evaluate_now):
        nonlocal evaluation_and_save_s
        if not np.isfinite(losses).all():
            raise FloatingPointError(f"Nonfinite {method} loss at step {step}")
        save_json(out / "progress.json", dict(step=step, elapsed_s=perf_counter() - start))
        if evaluate_now:
            evaluation_started = perf_counter()
            training_s = evaluation_started - start - evaluation_and_save_s
            report = evaluate_target(trained_model, cases, family, env, mean, std, device, meta["history"])
            verify_evaluation(report, target_cases)
            save_json(out / f"evaluation_step_{step}.json",
                      dict(step=step, audit=audit, training_s=training_s, reports={"actor": report}))
            print(f"RESULT {method} {mode} budget={budget} step={step} cost={report['mean_cost']:.6f}", flush=True)
            checkpoint_meta = dict(meta, **manifest)
            checkpoint_meta["steps"] = step
            torch.save(dict(model=trained_model.state_dict(), mean=mean, std=std, step=step,
                            manifest=checkpoint_meta), out / f"checkpoint_step_{step}.pt")
            evaluation_and_save_s += perf_counter() - evaluation_started

    initial = model.state_dict()
    if method == "sg_sac":
        TRAINERS[method](data, prepare_physics(data, meta["history"]),
                         batches, args, on_progress, initial_state=initial)
    else:
        current, successor = replay_histories(data, meta["history"])
        TRAINERS[method](dict(data, state=current, successor=successor), batches, args,
                         on_progress, initial_state=initial)
    save_json(out / "complete.json", dict(step=args.steps, elapsed_s=perf_counter() - start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("budget", type=int, choices=(0, 5, 10, 15))
    parser.add_argument("output", type=Path)
    parser.add_argument("--env", choices=ENVIRONMENTS, default="real")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--family", choices=TARGET_FAMILIES)
    parser.add_argument("--archive-root", type=Path, default=Path("."))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if bool(args.family) != bool(args.budget):
        parser.error("Use --family with a positive target budget. Budget zero evaluates all families.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    finetune(args.method, args.budget, args.output, archive=args.archive_root, env=args.env,
             seed=args.seed, family=args.family, device=torch.device(args.device))


if __name__ == "__main__":
    main()

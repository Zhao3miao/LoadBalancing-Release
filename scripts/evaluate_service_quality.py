"""Evaluate service quality on one carrier capacity and one training reward."""

import argparse
from pathlib import Path

import torch
import yaml

from common.artifact_paths import artifact_path

from data.dataset import save_json
from data.evaluator import evaluate_actions, evaluate_model, load_eval_cases
from models.checkpoint import load_checkpoint
from scripts.run_sg_sac_2mbps import SPEC, behavior_decision
from summarize_results import safe_reference


def main():
    spec = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("."))
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--env", choices=spec["environment"]["scenario_sets"], required=True)
    parser.add_argument("--seed", type=int, choices=spec["training"]["seeds"], required=True)
    parser.add_argument("--prbs", type=int, choices=(50, 75, 100), required=True)
    parser.add_argument("--training-reward", choices=("original", "penalty"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(1)
    device = torch.device(args.device)
    root = (args.results_root or args.archive_root / "results").resolve()
    reward_type = "structured_mlb_tp" if args.training_reward == "penalty" else "structured_mlb"
    shortfall_weight = 1.0 if args.training_reward == "penalty" else 0.0
    cases = load_eval_cases(
        args.env,
        scenario_root=args.archive_root / "scenarios/target" / args.env,
        total_prbs=args.prbs,
        reward_type=reward_type,
        shortfall_weight=shortfall_weight,
    )
    phase = f"{args.prbs}_{args.training_reward}"
    context = dict(seed=args.seed, environment=args.env, prb=args.prbs, reward=args.training_reward)
    results = {}
    for method in spec["methods"]["main_controllers"]:
        if method != "static" or args.seed == spec["training"]["seeds"][0]:
            decision = behavior_decision(method, args.env, cases, args.seed)
            metrics = evaluate_actions(decision, cases, args.env, include_p10=True)
            results[f"{phase}/{args.env}/{method}"] = dict(context, method=method, metrics=metrics)
    for method in spec["methods"]["main_learned"]:
        run = root / "throughput" / phase / args.env / method / f"seed_{args.seed}"
        if (run / "reference.json").is_file():
            run = safe_reference(root, run / "reference.json")
        checkpoint = run / "checkpoint_step_10000.pt"
        model, mean, std, meta = load_checkpoint(checkpoint, device=device)
        if int(meta.get("total_prbs", 50)) != args.prbs:
            raise ValueError(f"Incorrect carrier capacity in {checkpoint}")
        metrics = evaluate_model(model, cases, args.env, mean, std, device,
                                 history=int(meta["history"]), include_p10=True)
        recorded_path = artifact_path(checkpoint) or artifact_path(checkpoint, root=root)
        results[f"{phase}/{args.env}/{method}"] = dict(context, method=method, metrics=metrics,
                                                       checkpoint=recorded_path)
    save_json(args.output, results)


if __name__ == "__main__":
    main()

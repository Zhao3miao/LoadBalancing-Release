"""Evaluate trained policies and the learned-reward MPC baseline."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from common.artifact_paths import PROJECT_ROOT, artifact_path

from algorithms.mpc import LearnedRewardMPC, fit_learned_reward_head, load_learned_reward_head
from data.dataset import load_training_data, prepare_physics, save_json
from data.evaluator import evaluate_actions, evaluate_model, evaluate_rsrp_substitution, load_eval_cases
from models.checkpoint import load_checkpoint
from models.components import DEFAULT_HYSTERESIS, EPISODE_STEPS
from models.sg_sac import SGSACModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--scenario-root", type=Path, default=None)
    intervention = parser.add_mutually_exclusive_group()
    intervention.add_argument("--repeat-current", action="store_true")
    intervention.add_argument("--rsrp-input", choices=("current-as-next", "true-next"))
    intervention.add_argument("--base-only", action="store_true")
    parser.add_argument("--include-p10", action="store_true")
    parser.add_argument("--standard-reward", action="store_true",
                        help="Report service-quality costs using the standard reward.")
    parser.add_argument("--mpc-horizons", type=int, nargs="+", default=())
    reward_source = parser.add_mutually_exclusive_group()
    reward_source.add_argument("--mpc-reward-head", type=Path, help="Load the archived MPC reward.pt.")
    reward_source.add_argument("--data-root", type=Path, help="Fit the MPC reward head from offline data.")
    args = parser.parse_args()
    if args.mpc_horizons and min(args.mpc_horizons) < 1:
        parser.error("MPC horizons must be positive")
    if bool(args.mpc_horizons) != bool(args.mpc_reward_head or args.data_root):
        parser.error("Use --mpc-horizons with --mpc-reward-head or --data-root")

    torch.set_num_threads(1)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model, mean, std, meta = load_checkpoint(args.checkpoint, device=device)
    if (args.repeat_current or args.rsrp_input or args.base_only) and not isinstance(model, SGSACModel):
        parser.error("The selected intervention requires SG-SAC")
    if args.base_only and not hasattr(model.actor, "modulation"):
        parser.error("The selected checkpoint does not have a modulation head")

    archived_scenarios = PROJECT_ROOT / meta["scenario_root"] if meta.get("scenario_root") else None
    scenario_root = args.scenario_root or (archived_scenarios if archived_scenarios and archived_scenarios.is_dir() else None)
    cases = load_eval_cases(
        meta["env"],
        scenario_root=scenario_root,
        test_configs_per_scene=int(meta.get("test_configs_per_scene", 10)),
        total_prbs=int(meta.get("total_prbs", 50)),
        user_demand_bps=float(meta.get("user_demand_bps", 2000000.0)),
        reward_type="structured_mlb" if args.standard_reward else meta.get("reward_type", "structured_mlb"),
        load_weight=float(meta.get("load_weight", 1.0)),
        shortfall_weight=0.0 if args.standard_reward else meta.get("shortfall_weight"),
        handover_weight=float(meta.get("handover_weight", 1.0)),
    )

    history = int(meta.get("history", 5))
    hysteresis = DEFAULT_HYSTERESIS
    reports = {}

    t0 = perf_counter()
    reports["actor"] = evaluate_model(
        model, cases, meta["env"], mean, std, device,
        history=history, hysteresis=hysteresis, include_p10=args.include_p10,
    )
    actor_elapsed = perf_counter() - t0
    print(f"actor mean_cost={reports['actor']['mean_cost']:.6f} ({actor_elapsed:.2f}s)", flush=True)

    if args.repeat_current:
        reports["actor_repeat_current"] = evaluate_model(
            model, cases, meta["env"], mean, std, device,
            history=history, hysteresis=hysteresis, repeat_current=True,
        )
        print(f"repeat_current mean_cost={reports['actor_repeat_current']['mean_cost']:.6f}", flush=True)
    if args.rsrp_input:
        reports[args.rsrp_input] = evaluate_rsrp_substitution(
            model, cases, meta["env"], mean, std, device, history=history,
            true_next=args.rsrp_input == "true-next",
        )
    if args.base_only:
        hook = model.actor.modulation.register_forward_hook(
            lambda _module, _inputs, correction: torch.zeros_like(correction))
        try:
            reports["base_only"] = evaluate_model(model, cases, meta["env"], mean, std, device, history=history)
        finally:
            hook.remove()

    if args.mpc_horizons:
        if not isinstance(model, SGSACModel):
            raise ValueError("MPC evaluation requires an SG-SAC checkpoint")
        if args.mpc_reward_head:
            reward_head = load_learned_reward_head(args.mpc_reward_head, device)
        else:
            data, _, _, _ = load_training_data(
                args.data_root, int(meta["configs"]), device, data_seed=int(meta.get("data_seed", 42)),
                normalization=(mean, std),
            )
            physics = prepare_physics(data, history)
            reward_head = fit_learned_reward_head(model, data, physics["frames"], hysteresis, seed=int(meta["seed"]))
        planner = LearnedRewardMPC(model, mean, std, hysteresis, reward_head=reward_head)
        for horizon in args.mpc_horizons:
            generators = [torch.Generator().manual_seed(42 + 100003 * d) for d in range(horizon)]
            tick = [0]

            def mpc_action(trajectory, raw, load):
                step_h = min(horizon, EPISODE_STEPS - tick[0])
                tick[0] += 1
                t_state = torch.as_tensor(trajectory, device=device)
                t_raw = torch.as_tensor(raw, device=device)
                t_load = torch.as_tensor(load, device=device)
                return planner.plan(t_state, t_raw, t_load, step_h, generators).cpu().numpy()

            reports[f"mpc_{horizon}"] = evaluate_actions(
                mpc_action, cases, meta["env"], mean=mean, std=std, history=history,
            )
            print(f"mpc_{horizon} mean_cost={reports[f'mpc_{horizon}']['mean_cost']:.6f}", flush=True)

    if args.output is not None:
        save_json(args.output, dict(checkpoint=artifact_path(args.checkpoint), manifest=meta, reports=reports))


if __name__ == "__main__":
    main()

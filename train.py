"""Unified offline training entry point for SG-SAC and all baseline methods."""

import argparse
from pathlib import Path

import numpy as np
import torch

from common.artifact_paths import artifact_path

from algorithms import TRAINERS
from algorithms.common import (
    OFFLINE_ACTOR_LR,
    OFFLINE_ACTOR_WD,
    OFFLINE_AUX_LR,
    OFFLINE_BATCH_SIZE,
    OFFLINE_CRITIC_LR,
    OFFLINE_ENTROPY_ALPHA,
    OFFLINE_EVAL_INTERVAL,
    OFFLINE_GAMMA,
    OFFLINE_REWARD_SCALE,
    OFFLINE_SYM_PENALTY,
    OFFLINE_TAU,
    OFFLINE_TRAIN_STEPS,
)
from data.dataset import (
    ENVIRONMENTS,
    TARGET_FAMILIES,
    load_training_data,
    prepare_physics,
    replay_histories,
    save_json,
)
from data.evaluator import evaluate_model, load_eval_cases
from models import METHODS
from models.components import DEFAULT_HYSTERESIS, EPISODE_STEPS
from models.sg_sac import DEFAULT_MODULATION_DROPOUT


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)

    # Task & dataset arguments
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--env", choices=ENVIRONMENTS, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--scenario-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--configs", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data-seed", type=int, default=42)
    parser.add_argument("--history", type=int, default=None)

    # Training hyperparameters
    parser.add_argument("--steps", type=int, default=OFFLINE_TRAIN_STEPS)
    parser.add_argument("--eval-every", type=int, default=OFFLINE_EVAL_INTERVAL)
    parser.add_argument("--test-configs-per-scene", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--critic-lr", type=float, default=OFFLINE_CRITIC_LR)
    parser.add_argument("--actor-lr", type=float, default=OFFLINE_ACTOR_LR)
    parser.add_argument("--actor-wd", type=float, default=OFFLINE_ACTOR_WD)
    parser.add_argument("--aux-lr", type=float, default=OFFLINE_AUX_LR)
    parser.add_argument("--alpha", type=float, default=OFFLINE_ENTROPY_ALPHA)
    parser.add_argument("--sym-penalty", type=float, default=None)

    # Baseline-specific hyperparameters
    parser.add_argument("--iql-expectile", type=float, default=0.7)
    parser.add_argument("--iql-beta", type=float, default=3.0)
    parser.add_argument("--awac-lambda", type=float, default=1.0)
    parser.add_argument("--cql-alpha", type=float, default=1.0)
    parser.add_argument("--td3bc-alpha", type=float, default=2.5)

    # Paper ablations (SG-SAC only)
    parser.add_argument("--flat-actor", action="store_true",
                        help="Ablation: replace directed-link actor with parameter-matched flat MLP")
    parser.add_argument("--mlp-actor", action="store_true",
                        help="Baseline: keep SG-SAC critic and replace actor with pure MLP (no modulation)")
    parser.add_argument("--flat-assoc", action="store_true",
                        help="Ablation: replace 3GPP A3 association response with flat association MLP")
    parser.add_argument("--set-critic", action="store_true",
                        help="Ablation: keep the physical actor and train Set-SAC twin critics")
    parser.add_argument("--one-step", action="store_true",
                        help="Ablation: regress critic to immediate reward only (gamma = 0)")
    parser.add_argument("--modulation-dropout", type=float, default=None,
                        help="Probability of dropping the Actor correction during training (SG-SAC default: 0.25)")

    # Environment / MDP parameters
    parser.add_argument("--user_demand_bps", type=float, default=2000000.0)
    parser.add_argument("--total_prbs", type=int, default=50)
    parser.add_argument("--reward_type", type=str, default="structured_mlb")
    parser.add_argument("--load_weight", type=float, default=1.0)
    parser.add_argument("--shortfall_weight", type=float, default=None)
    parser.add_argument("--handover_weight", type=float, default=1.0)
    return parser


def run(args):
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    is_sg = args.method == "sg_sac"
    set_critic = getattr(args, "set_critic", False)
    mlp_actor = getattr(args, "mlp_actor", False)
    if not is_sg and (args.flat_actor or mlp_actor or args.flat_assoc or set_critic or args.one_step or args.modulation_dropout is not None):
        raise ValueError("The SG-SAC ablation and modulation options require --method sg_sac")
    if args.flat_actor and mlp_actor:
        raise ValueError("Cannot combine --flat-actor and --mlp-actor")
    if is_sg:
        if args.modulation_dropout is None:
            args.modulation_dropout = DEFAULT_MODULATION_DROPOUT
        if not 0.0 <= args.modulation_dropout < 1.0:
            raise ValueError("--modulation-dropout must be in [0, 1)")

    default_history = 1 if args.method == "mlp_sac" else 5
    args.history = default_history if args.history is None else int(args.history)
    if args.history < 1:
        raise ValueError("--history must be positive")
    if args.method == "mlp_sac" and args.history != 1:
        raise ValueError("mlp_sac only supports --history 1")

    args.gamma = 0.0 if args.one_step else OFFLINE_GAMMA
    args.reward_scale = OFFLINE_REWARD_SCALE
    args.hysteresis = DEFAULT_HYSTERESIS
    if args.sym_penalty is None:
        args.sym_penalty = OFFLINE_SYM_PENALTY if is_sg else 0.0
    args.evaluation_steps = set(range(args.eval_every, args.steps + 1, args.eval_every)) | {args.steps}

    data, mean, std, files = load_training_data(
        args.data_root,
        args.configs,
        device,
        data_seed=args.data_seed,
    )

    if is_sg:
        physics = prepare_physics(data, args.history, include_history_state=set_critic)
    else:
        current, successor = replay_histories(data, args.history)
        data = dict(data, state=current, successor=successor)
        physics = None

    rng = np.random.default_rng(args.seed)
    batches = torch.as_tensor(rng.integers(len(data["state"]), size=(args.steps, OFFLINE_BATCH_SIZE)), device=device)

    eval_cases = load_eval_cases(
        args.env,
        scenario_root=args.scenario_root,
        test_configs_per_scene=args.test_configs_per_scene,
        total_prbs=args.total_prbs,
        user_demand_bps=args.user_demand_bps,
        reward_type=args.reward_type,
        load_weight=args.load_weight,
        shortfall_weight=args.shortfall_weight,
        handover_weight=args.handover_weight,
    )

    manifest = dict(
        method=args.method,
        env=args.env,
        configs=args.configs,
        history=args.history,
        seed=args.seed,
        data_seed=args.data_seed,
        files=[artifact_path(path) or artifact_path(path, root=args.data_root) for path in files],
        train_trajectories=len(data["state"]) // EPISODE_STEPS,
        training_rows=len(data["state"]),
        batch_size=OFFLINE_BATCH_SIZE,
        reward_scale=args.reward_scale,
        gamma=args.gamma,
        tau=OFFLINE_TAU,
        evaluation_steps=sorted(args.evaluation_steps),
        evaluation_scenes=list(TARGET_FAMILIES),
        test_configs_per_scene=args.test_configs_per_scene,
        steps=args.steps,
        device=str(device),
        actor_lr=args.actor_lr,
        actor_wd=args.actor_wd,
        critic_lr=args.critic_lr,
        alpha=args.alpha,
        user_demand_bps=args.user_demand_bps,
        total_prbs=args.total_prbs,
        reward_type=args.reward_type,
        load_weight=args.load_weight,
        shortfall_weight=args.shortfall_weight,
        handover_weight=args.handover_weight,
    )
    if args.scenario_root is not None:
        recorded_root = artifact_path(args.scenario_root)
        if recorded_root is not None:
            manifest["scenario_root"] = recorded_root
    if is_sg:
        manifest.update(
            aux_lr=args.aux_lr,
            sym_penalty=args.sym_penalty,
            flat_actor=bool(args.flat_actor),
            flat_assoc=bool(args.flat_assoc),
            one_step=bool(args.one_step),
            modulation_dropout=args.modulation_dropout,
        )
        if set_critic:
            manifest["set_critic"] = True
        if mlp_actor:
            manifest["mlp_actor"] = True
    elif args.method == "set_iql":
        manifest.update(iql_expectile=args.iql_expectile, iql_beta=args.iql_beta)
    elif args.method == "set_awac":
        manifest.update(awac_lambda=args.awac_lambda)
    elif args.method == "set_cql":
        manifest.update(cql_alpha=args.cql_alpha)
    elif args.method == "set_td3bc":
        manifest.update(td3bc_alpha=args.td3bc_alpha)

    save_json(args.output / "manifest.json", manifest)

    def on_progress(step, losses, model, audit, evaluate_now):
        if not np.isfinite(losses).all():
            raise FloatingPointError(f"Nonfinite losses at step {step}: {losses}")
        save_json(args.output / "progress.json", dict(step=step, losses=losses, gradient_audit=audit))
        if not evaluate_now:
            return
        ckpt_path = args.output / f"checkpoint_step_{step}.pt"
        tmp_path = ckpt_path.with_suffix(".tmp")
        torch.save(
            dict(model=model.state_dict(), mean=mean, std=std, step=step, manifest=manifest),
            tmp_path,
        )
        tmp_path.replace(ckpt_path)

        result = evaluate_model(
            model, eval_cases, args.env, mean, std, device,
            history=args.history, hysteresis=args.hysteresis,
        )
        reports = {"actor": result}
        save_json(
            args.output / f"evaluation_step_{step}.json",
            dict(**manifest, step=step, gradient_audit=audit, reports=reports),
        )
        print(f"{args.method} step={step}/{args.steps} C/D/E mean cost={result['mean_cost']:.6f}", flush=True)

    trainer = TRAINERS[args.method]
    if is_sg:
        trainer(data, physics, batches, args, on_progress)
    else:
        trainer(data, batches, args, on_progress)
    save_json(args.output / "complete.json", dict(step=args.steps))


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not 1 <= args.configs <= 300 or min(args.steps, args.eval_every) <= 0:
        parser.error("Expected 1 <= configs <= 300 and positive steps / eval-every")
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        run(args)
    except Exception as error:
        save_json(args.output / "failed.json", dict(error=repr(error)))
        raise


if __name__ == "__main__":
    main()

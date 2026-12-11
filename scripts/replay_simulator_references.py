"""Replay the exact actions stored for the simulator references."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from common.artifact_paths import artifact_path

from data.dataset import save_json
from data.evaluator import evaluate_actions, load_eval_cases
from models.components import ACTIONS, EPISODE_STEPS


MODES = ("sim_0", "sim_1", "sim_3", "sim_5", "absolute_greedy", "full_sequence")


def replay(cases, episodes, env, mode):
    lookup = {(row["scene"], row["config"]): row["runs"][mode] for row in episodes if row["family"] == env}
    records = [lookup[(scene, name)] for scene, name, _ in cases]
    actions = np.asarray([row["actions"] for row in records], dtype=np.float32).transpose(1, 0, 2)
    if actions.shape != (EPISODE_STEPS, len(cases), ACTIONS):
        raise ValueError(f"Unexpected archived actions for {env}/{mode}")
    cases = deepcopy(cases)
    if mode == "absolute_greedy":
        for _, _, config in cases:
            config["action_config"]["mode"] = "absolute"
    sequence = iter(actions)
    result = evaluate_actions(lambda *_: next(sequence), cases, env, history=1)
    np.testing.assert_allclose([ep["cost"] for ep in result["episodes"]],
                               [row["cost"] for row in records], rtol=0, atol=1e-6)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("."))
    parser.add_argument("--env", choices=("real", "synthetic_gm"), required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    episodes_file = args.archive_root / "results/planning/simulator_lookahead/episodes.json"
    episodes = json.loads(episodes_file.read_text(encoding="utf-8"))
    cases = load_eval_cases(args.env, scenario_root=args.archive_root / "scenarios/target" / args.env)
    results = {}
    for mode in args.modes:
        results[mode] = replay(cases, episodes, args.env, mode)
        print(f"{args.env}/{mode} mean_cost={results[mode]['mean_cost']:.6f}", flush=True)
    source = artifact_path(episodes_file) or artifact_path(episodes_file, root=args.archive_root)
    save_json(args.output, dict(environment=args.env, episodes_file=source, reports=results))


if __name__ == "__main__":
    main()

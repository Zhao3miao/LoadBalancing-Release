"""Render the archived SG-SAC policy in the two held-out environments."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
from PIL import Image, ImageChops
import torch

from common.artifact_paths import PROJECT_ROOT
from data.dataset import TARGET_FAMILIES
from data.evaluator import evaluate_model, load_eval_cases
from models.checkpoint import load_checkpoint
from models.components import EPISODE_STEPS


SCENES = dict(zip("CDE", TARGET_FAMILIES))
OUTPUT_NAMES = {"real": "real_animation.gif", "synthetic_gm": "synthetic_animation.gif"}
MDP_FIELDS = ("total_prbs", "user_demand_bps", "reward_type", "load_weight",
              "shortfall_weight", "handover_weight")


def crop_frames(frames, padding=16):
    """Use the same crop for every frame so the map stays in place."""
    height, width = frames[0].shape[:2]
    background = Image.new("RGB", (width, height), "white")
    bounds = [ImageChops.difference(Image.fromarray(frame).convert("RGB"), background).getbbox()
              for frame in frames]
    left = max(0, min(box[0] for box in bounds) - padding)
    top = max(0, min(box[1] for box in bounds) - padding)
    right = min(width, max(box[2] for box in bounds) + padding)
    bottom = min(height, max(box[3] for box in bounds) + padding)
    for index, frame in enumerate(frames):
        frames[index] = frame[top:bottom, left:right].copy()


def render_case(archive, environment, scene, config_index):
    checkpoint = archive / "results/main" / environment / "sg_sac/seed_42/checkpoint_step_10000.pt"
    model, mean, std, meta = load_checkpoint(checkpoint)
    if meta["method"] != "sg_sac":
        raise ValueError(f"Expected an SG-SAC checkpoint at {checkpoint}")
    cases = load_eval_cases(
        environment, scenario_root=archive / "scenarios/target" / environment,
        test_configs_per_scene=config_index + 1,
        **{key: meta[key] for key in MDP_FIELDS if key in meta},
    )
    case = [case for case in cases
            if case[0] == SCENES[scene] and int(Path(case[1]).stem.rsplit("_", 1)[1]) == config_index]
    if len(case) != 1:
        raise ValueError(f"Expected one Target {scene} configuration {config_index} in {environment}")

    output = PROJECT_ROOT / "plot" / OUTPUT_NAMES[environment]
    with TemporaryDirectory(dir=str(output.parent), prefix=".render-") as temporary:
        recording = Path(temporary) / output.name
        config = case[0][2]
        config["save_animation_path"] = str(recording)
        if environment == "real":
            config["osm_file_path"] = str(PROJECT_ROOT / "real_scenarios/sdnu.osm")

        rendered = None

        def record_frame(env, step):
            nonlocal rendered
            if step == 0:
                return
            rendered = env
            env.render(mode="rgb_array")
            if environment == "real" and not env.map_loaded:
                raise RuntimeError("The OSM road network is required to render the map-based scenario")

        try:
            result = evaluate_model(model, case, environment, mean, std, "cpu",
                                    history=meta["history"], on_frame=record_frame)
            crop_frames(rendered.frames)
        finally:
            if rendered is not None:
                rendered.close()
        with Image.open(recording) as gif:
            if gif.n_frames != EPISODE_STEPS:
                raise RuntimeError(f"Expected {EPISODE_STEPS} frames in {output.name}, found {gif.n_frames}")
        recording.replace(output)
    print(f"{environment}, Target {scene} configuration {config_index}: "
          f"{result['mean_cost']:.3f}, saved plot/{output.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--scene", choices=SCENES, default="E")
    parser.add_argument("--config", type=int, choices=range(10), default=0)
    args = parser.parse_args()
    matplotlib.use("Agg")
    torch.set_num_threads(1)
    for environment in OUTPUT_NAMES:
        render_case(args.archive_root, environment, args.scene, args.config)


if __name__ == "__main__":
    main()

"""Standalone Gauss-Markov synthetic scenario generator.

Implements the standard Gauss-Markov mobility model (Liang & Haas, 1999;
Camp et al., 2002) while preserving the exact YAML schema and 5 scenario
families of ``synthetic_scenarios/generate_scenario.py`` so generated scenes
can be loaded directly by ``env/cio_load_balancing_env.py`` and
``synthetic_scenarios/collect_offline_data.py``.
"""

import argparse
import math
import os
import random
from pathlib import Path

import numpy as np
import yaml


SCENARIO_SEED_SCHEME_VERSION = 5
SCENARIO_MASTER_SEED = 42
FIXED_NUM_USERS = 50
SCENARIO_FAMILY_STRIDE = 1000
SCENARIO_FAMILY_IDS = {
    "train_BS1_right_BS2_right": 101,
    "train_BS2_left_BS3_left": 102,
    "test_BS1_right_BS2_loiter_BS3_left": 201,
    "test_BS1_right_BS2_right_BS3_left": 202,
    "test_BS1_right_BS3_left": 203,
}
SCENARIO_OUTPUT_ROOT = Path(__file__).resolve().parent / "scenarios_gm"

try:
    YAML_DUMPER = yaml.CSafeDumper
except AttributeError:
    YAML_DUMPER = yaml.SafeDumper


def wrap_angle(angle):
    """Wrap angle in radians to (-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def scenario_instance_seed(scenario_id, scenario_index):
    """Return a reproducible seed unique to a scenario family and instance."""
    if scenario_id not in SCENARIO_FAMILY_IDS:
        raise ValueError(
            f"Missing stable family id for scenario_id={scenario_id!r}."
        )
    if scenario_index < 0 or scenario_index >= SCENARIO_FAMILY_STRIDE:
        raise ValueError(
            f"scenario_index must be in [0, {SCENARIO_FAMILY_STRIDE})."
        )
    family_id = SCENARIO_FAMILY_IDS[scenario_id]
    return (
        SCENARIO_MASTER_SEED
        + family_id * SCENARIO_FAMILY_STRIDE
        + int(scenario_index)
    )


def build_layout(bs_spacing=500.0, scene_height=500.0, region_half_size=150.0):
    """Build 3-BS collinear layout and per-BS initial spawning regions.

    Default ``bs_spacing=500.0`` reproduces the exact legacy geometry:
    width=1500, height=500, BS at x in [250, 750, 1250], y=250.
    """
    margin_x = 0.5 * bs_spacing
    scene_width = 3.0 * bs_spacing
    center_y = 0.5 * scene_height
    bs_xs = {
        1: margin_x,
        2: margin_x + bs_spacing,
        3: margin_x + 2.0 * bs_spacing,
    }
    half_x = min(region_half_size, 0.35 * bs_spacing)
    half_y = min(region_half_size, 0.35 * scene_height)
    server_regions = {
        bs_id: {
            "x_range": [max(10.0, x - half_x), min(scene_width - 10.0, x + half_x)],
            "y_range": [
                max(10.0, center_y - half_y),
                min(scene_height - 10.0, center_y + half_y),
            ],
        }
        for bs_id, x in bs_xs.items()
    }
    base_stations = [
        {
            "id": bs_id,
            "position": [float(bs_xs[bs_id]), float(center_y)],
            "tx_power": 46,
            "frequency": 1800,
            "bandwidth": 20,
        }
        for bs_id in (1, 2, 3)
    ]
    return float(scene_width), float(scene_height), base_stations, server_regions


def _boundary_mean_direction(pos, scene_width, scene_height, margin=50.0):
    """Camp et al. (2002) boundary steering direction when near map edges."""
    x, y = pos
    vx = 0.0
    vy = 0.0
    if x < margin:
        vx += 1.0
    elif x > scene_width - margin:
        vx -= 1.0
    if y < margin:
        vy += 1.0
    elif y > scene_height - margin:
        vy -= 1.0
    if vx == 0.0 and vy == 0.0:
        return None
    return math.atan2(vy, vx)


def generate_gauss_markov_trajectory(
    start_pos,
    mean_speed_mps,
    total_time,
    scene_width,
    scene_height,
    movement_pattern="random",
    target_direction=None,
    target_point=None,
    loiter_radius=150.0,
    alpha=0.80,
    angle_std=0.45,
    loiter_angle_std=0.55,
    speed_std_ratio=0.15,
    boundary_margin=50.0,
):
    """Generate a single-user trajectory using the Gauss-Markov mobility model.

    State update per step (dt = 1 s):
        s_t = clip(alpha * s_{t-1} + (1 - alpha) * s_bar
                   + sqrt(1 - alpha^2) * sigma_s * N(0, 1), 0.5*s_bar, 1.5*s_bar)
        theta_t = wrap(theta_{t-1}
                       + (1 - alpha_dir) * wrap(theta_bar - theta_{t-1})
                       + sqrt(1 - alpha_dir^2) * sigma_theta * N(0, 1))
    """
    time_interval = 1.0
    total_steps = int(total_time / time_interval)
    alpha = float(max(0.0, min(0.99, alpha)))
    noise_scale_s = math.sqrt(max(0.0, 1.0 - alpha * alpha))
    sigma_s = float(speed_std_ratio) * float(mean_speed_mps)
    s_min = 0.5 * float(mean_speed_mps)
    s_max = 1.5 * float(mean_speed_mps)

    current_pos = [float(start_pos[0]), float(start_pos[1])]
    current_speed = float(mean_speed_mps)

    if movement_pattern == "directional" and target_direction is not None:
        current_angle = wrap_angle(
            float(target_direction) + random.gauss(0.0, float(angle_std))
        )
    elif movement_pattern == "attraction" and target_point is not None:
        init_dir = math.atan2(
            target_point[1] - current_pos[1], target_point[0] - current_pos[0]
        )
        current_angle = wrap_angle(init_dir + random.gauss(0.0, float(angle_std)))
    else:
        current_angle = random.uniform(-math.pi, math.pi)

    trajectory = [{"step": 0, "time": 0, "position": list(current_pos)}]

    for step in range(1, total_steps + 1):
        # 1. Determine mean direction theta_bar and effective memory alpha_dir.
        alpha_dir = alpha
        sigma_theta = float(angle_std)
        mean_angle = current_angle  # pure inertial drift if unconstrained

        if movement_pattern == "directional" and target_direction is not None:
            mean_angle = float(target_direction)
        elif movement_pattern == "attraction" and target_point is not None:
            mean_angle = math.atan2(
                target_point[1] - current_pos[1], target_point[0] - current_pos[0]
            )
        elif movement_pattern == "repulsion" and target_point is not None:
            mean_angle = wrap_angle(
                math.atan2(
                    target_point[1] - current_pos[1], target_point[0] - current_pos[0]
                )
                + math.pi
            )
        elif movement_pattern == "loiter" and target_point is not None:
            dx = target_point[0] - current_pos[0]
            dy = target_point[1] - current_pos[1]
            dist = math.hypot(dx, dy)
            sigma_theta = float(loiter_angle_std)
            if dist > float(loiter_radius):
                # Outside loiter disk: smoothly steer mean heading back to center.
                mean_angle = math.atan2(dy, dx)
                alpha_dir = min(alpha, 0.70)
            else:
                # Inside loiter disk: inertial random walk (zero mean pull).
                mean_angle = current_angle

        # 2. Boundary buffer steering (Camp et al., 2002).
        boundary_dir = _boundary_mean_direction(
            current_pos, scene_width, scene_height, margin=boundary_margin
        )
        if boundary_dir is not None:
            mean_angle = boundary_dir
            alpha_dir = min(alpha_dir, 0.65)

        # 3. Gauss-Markov speed and heading updates.
        current_speed = (
            alpha * current_speed
            + (1.0 - alpha) * mean_speed_mps
            + noise_scale_s * sigma_s * random.gauss(0.0, 1.0)
        )
        current_speed = max(s_min, min(s_max, current_speed))

        noise_scale_th = math.sqrt(max(0.0, 1.0 - alpha_dir * alpha_dir))
        angle_pull = (1.0 - alpha_dir) * wrap_angle(mean_angle - current_angle)
        current_angle = wrap_angle(
            current_angle
            + angle_pull
            + noise_scale_th * sigma_theta * random.gauss(0.0, 1.0)
        )

        # 4. Position advance with safe scene-bounds clamp.
        dx = current_speed * time_interval * math.cos(current_angle)
        dy = current_speed * time_interval * math.sin(current_angle)
        new_x = current_pos[0] + dx
        new_y = current_pos[1] + dy

        # Soft reflection if a fast step ever touches the hard boundary.
        if new_x < 0.0 or new_x > scene_width:
            new_x = max(0.0, min(scene_width, new_x))
            current_angle = wrap_angle(math.pi - current_angle)
        if new_y < 0.0 or new_y > scene_height:
            new_y = max(0.0, min(scene_height, new_y))
            current_angle = wrap_angle(-current_angle)

        current_pos = [float(new_x), float(new_y)]
        trajectory.append(
            {
                "step": step,
                "time": float(step * time_interval),
                "position": list(current_pos),
            }
        )

    return trajectory


def _sample_initial_assignments(server_ids, server_params, num_users, init_dist):
    """Sample initial BS assignment per user."""
    user_counts_specified = any(
        params.get("user_count") is not None for params in server_params.values()
    )
    if user_counts_specified:
        assignments = []
        for server_id in server_ids:
            assignments.extend([server_id] * int(server_params[server_id].get("user_count", 0)))
        if len(assignments) < num_users:
            extra = np.random.choice(server_ids, size=num_users - len(assignments)).tolist()
            assignments.extend(extra)
        return assignments[:num_users]

    if init_dist == "multinomial":
        # Matches real_scenarios/generate_scenarios.py (balanced multinomial).
        assignments = list(server_ids)
        remaining = num_users - len(assignments)
        if remaining > 0:
            assignments.extend(random.choice(server_ids) for _ in range(remaining))
        return assignments

    if init_dist == "dirichlet":
        # Matches legacy synthetic_scenarios/generate_scenario.py.
        min_per_server = 5
        if len(server_ids) > 1:
            weights = np.random.dirichlet(np.ones(len(server_ids)), size=1)[0]
        else:
            weights = [1.0]
        assignments = []
        for server_id in server_ids:
            assignments.extend([server_id] * min_per_server)
        remaining = num_users - len(assignments)
        if remaining > 0:
            assignments.extend(
                np.random.choice(server_ids, size=remaining, p=weights).tolist()
            )
        return assignments

    raise ValueError(f"Unsupported init_dist={init_dist!r}")


def generate_gm_scenario_config(
    num_users_range,
    speed_range,
    server_configs,
    *,
    total_time=100.0,
    output_file=None,
    movement_pattern="random",
    target_direction=None,
    target_point=None,
    alpha=0.80,
    angle_std=0.45,
    loiter_angle_std=0.55,
    speed_std_ratio=0.15,
    bs_spacing=500.0,
    init_dist="dirichlet",
):
    """Generate one Gauss-Markov synthetic scenario YAML."""
    num_users = random.randint(num_users_range[0], num_users_range[1])
    total_steps = int(total_time)
    scene_width, scene_height, base_stations, server_regions = build_layout(
        bs_spacing=bs_spacing
    )
    bs_pos_map = {bs["id"]: bs["position"] for bs in base_stations}

    config = {
        "scene": {
            "width": scene_width,
            "height": scene_height,
            "total_time": float(total_time),
            "total_steps": total_steps,
        },
        "base_stations": base_stations,
        "hysteresis_config": {"enabled": True, "value": 3.0},
        "reward_config": {"type": "load_balance"},
        "cio_config": {"min_value": -6, "max_value": 6, "step_size": 0.5},
        "network_config": {
            "noise_floor": -104,
            "shadow_fading_std": 8,
            "penetration_loss": 10,
            "receiver_noise_figure": 7,
            "thermal_noise_density": -174,
            "constant_bit_rate": 1,
            "mobility_model": "gauss_markov",
            "gm_alpha": float(alpha),
            "gm_angle_std": float(angle_std),
            "gm_loiter_angle_std": float(loiter_angle_std),
            "gm_speed_std_ratio": float(speed_std_ratio),
            "bs_spacing": float(bs_spacing),
            "init_dist": str(init_dist),
        },
    }

    active_servers = []
    server_params = {}
    for server_config in server_configs:
        server_id = int(server_config["id"])
        active_servers.append(server_id)
        tp = server_config.get("target_point", target_point)
        if server_config.get("movement_pattern") == "loiter":
            tp = list(bs_pos_map[server_id])
        server_params[server_id] = {
            "movement_pattern": server_config.get("movement_pattern", movement_pattern),
            "target_direction": server_config.get("target_direction", target_direction),
            "target_point": tp,
            "loiter_radius": float(server_config.get("loiter_radius", 150.0)),
            "speed_range": server_config.get("speed_range", speed_range),
            "user_count": server_config.get("user_count", None),
        }

    initial_server_assignments = _sample_initial_assignments(
        active_servers, server_params, num_users, init_dist
    )

    mobile_devices = []
    initial_connections = {}
    for i in range(1, num_users + 1):
        selected_server = int(initial_server_assignments[i - 1])
        param = server_params[selected_server]
        sr = param["speed_range"]
        user_speed = random.uniform(sr[0], sr[1])

        region = server_regions[selected_server]
        start_pos = [
            random.uniform(region["x_range"][0], region["x_range"][1]),
            random.uniform(region["y_range"][0], region["y_range"][1]),
        ]
        trajectory = generate_gauss_markov_trajectory(
            start_pos,
            user_speed,
            total_time,
            scene_width,
            scene_height,
            movement_pattern=param["movement_pattern"],
            target_direction=param["target_direction"],
            target_point=param["target_point"],
            loiter_radius=param["loiter_radius"],
            alpha=alpha,
            angle_std=angle_std,
            loiter_angle_std=loiter_angle_std,
            speed_std_ratio=speed_std_ratio,
        )
        mobile_devices.append(
            {
                "id": i,
                "trajectory": trajectory,
                "speed": float(user_speed),
            }
        )
        initial_connections[i] = selected_server

    config["mobile_devices"] = mobile_devices
    config["initial_connections"] = initial_connections
    config["users"] = num_users

    if output_file is not None:
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            yaml.dump(
                config,
                f,
                Dumper=YAML_DUMPER,
                default_flow_style=False,
                allow_unicode=True,
            )

    return config


def source_scenario_configs(num_scenarios=10):
    return [
        {
            "server_configs": [
                {
                    "id": 1,
                    "movement_pattern": "directional",
                    "target_direction": 0.0,
                    "speed_range": [5.0, 15.0],
                },
                {
                    "id": 2,
                    "movement_pattern": "directional",
                    "target_direction": 0.0,
                    "speed_range": [5.0, 15.0],
                },
            ],
            "num_scenarios": num_scenarios,
            "scenario_id": "train_BS1_right_BS2_right",
            "users_range": [FIXED_NUM_USERS, FIXED_NUM_USERS],
            "total_time": 100.0,
        },
        {
            "server_configs": [
                {
                    "id": 2,
                    "movement_pattern": "directional",
                    "target_direction": math.pi,
                    "speed_range": [5.0, 15.0],
                },
                {
                    "id": 3,
                    "movement_pattern": "directional",
                    "target_direction": math.pi,
                    "speed_range": [5.0, 15.0],
                },
            ],
            "num_scenarios": num_scenarios,
            "scenario_id": "train_BS2_left_BS3_left",
            "users_range": [FIXED_NUM_USERS, FIXED_NUM_USERS],
            "total_time": 100.0,
        },
    ]


def target_scenario_configs(num_scenarios=10):
    return [
        {
            "server_configs": [
                {
                    "id": 1,
                    "movement_pattern": "directional",
                    "target_direction": 0.0,
                    "speed_range": [5.0, 15.0],
                },
                {
                    "id": 2,
                    "movement_pattern": "directional",
                    "target_direction": 0.0,
                    "speed_range": [5.0, 15.0],
                },
                {
                    "id": 3,
                    "movement_pattern": "directional",
                    "target_direction": math.pi,
                    "speed_range": [5.0, 15.0],
                },
            ],
            "num_scenarios": num_scenarios,
            "scenario_id": "test_BS1_right_BS2_right_BS3_left",
            "users_range": [FIXED_NUM_USERS, FIXED_NUM_USERS],
            "total_time": 100.0,
        },
        {
            "server_configs": [
                {
                    "id": 1,
                    "movement_pattern": "directional",
                    "target_direction": 0.0,
                    "speed_range": [5.0, 15.0],
                },
                {
                    "id": 2,
                    "movement_pattern": "loiter",
                    "loiter_radius": 150.0,
                    "speed_range": [5.0, 15.0],
                },
                {
                    "id": 3,
                    "movement_pattern": "directional",
                    "target_direction": math.pi,
                    "speed_range": [5.0, 15.0],
                },
            ],
            "num_scenarios": num_scenarios,
            "scenario_id": "test_BS1_right_BS2_loiter_BS3_left",
            "users_range": [FIXED_NUM_USERS, FIXED_NUM_USERS],
            "total_time": 100.0,
        },
        {
            "server_configs": [
                {
                    "id": 1,
                    "movement_pattern": "directional",
                    "target_direction": 0.0,
                    "speed_range": [5.0, 15.0],
                },
                {
                    "id": 3,
                    "movement_pattern": "directional",
                    "target_direction": math.pi,
                    "speed_range": [5.0, 15.0],
                },
            ],
            "num_scenarios": num_scenarios,
            "scenario_id": "test_BS1_right_BS3_left",
            "users_range": [FIXED_NUM_USERS, FIXED_NUM_USERS],
            "total_time": 100.0,
        },
    ]


def generate_scenarios_from_config(
    config_dict,
    *,
    start_index=0,
    output_root=SCENARIO_OUTPUT_ROOT,
    alpha=0.80,
    angle_std=0.45,
    loiter_angle_std=0.55,
    speed_std_ratio=0.15,
    bs_spacing=500.0,
    init_dist="dirichlet",
):
    scenario_id = config_dict["scenario_id"]
    scenario_name = scenario_id
    for prefix in ("train_", "test_"):
        if scenario_name.startswith(prefix):
            scenario_name = scenario_name[len(prefix) :]

    stop_index = start_index + int(config_dict["num_scenarios"])
    if start_index < 0 or stop_index > SCENARIO_FAMILY_STRIDE:
        raise ValueError("Scenario indices must fit within the family's seed range")

    scenario_dir = Path(output_root) / scenario_name
    scenario_dir.mkdir(parents=True, exist_ok=True)

    for i in range(start_index, stop_index):
        output_path = os.path.join(scenario_dir, f"randomized_scenario_{i}.yaml")
        seed = scenario_instance_seed(scenario_id, i)
        random.seed(seed)
        np.random.seed(seed)
        generate_gm_scenario_config(
            config_dict["users_range"],
            [5.0, 15.0],
            server_configs=config_dict["server_configs"],
            total_time=config_dict["total_time"],
            output_file=output_path,
            alpha=alpha,
            angle_std=angle_std,
            loiter_angle_std=loiter_angle_std,
            speed_std_ratio=speed_std_ratio,
            bs_spacing=bs_spacing,
            init_dist=init_dist,
        )

    print(
        f"Generated {config_dict['num_scenarios']} GM scenarios in {scenario_dir} "
        f"(alpha={alpha}, angle_std={angle_std}, bs_spacing={bs_spacing}, init={init_dist})"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Generate Gauss-Markov synthetic scenarios (standalone)"
    )
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--num-scenarios", type=int, default=10)
    parser.add_argument("--output-root", type=Path, default=SCENARIO_OUTPUT_ROOT)
    parser.add_argument("--alpha", type=float, default=0.80)
    parser.add_argument("--angle-std", type=float, default=0.45)
    parser.add_argument("--loiter-angle-std", type=float, default=0.55)
    parser.add_argument("--speed-std-ratio", type=float, default=0.15)
    parser.add_argument("--bs-spacing", type=float, default=500.0)
    parser.add_argument(
        "--init-dist",
        choices=["dirichlet", "multinomial"],
        default="dirichlet",
    )
    parser.add_argument("--training-only", action="store_true")
    parser.add_argument("--testing-only", action="store_true")
    args = parser.parse_args()
    if args.training_only and args.testing_only:
        parser.error("--training-only and --testing-only are mutually exclusive")

    print(
        f"Generating Gauss-Markov synthetic scenarios "
        f"(users={FIXED_NUM_USERS}, n={args.num_scenarios}, alpha={args.alpha}, "
        f"angle_std={args.angle_std}, bs_spacing={args.bs_spacing}, init={args.init_dist})..."
    )
    if not args.testing_only:
        for cfg in source_scenario_configs(args.num_scenarios):
            generate_scenarios_from_config(
                cfg,
                start_index=args.start_index,
                output_root=args.output_root,
                alpha=args.alpha,
                angle_std=args.angle_std,
                loiter_angle_std=args.loiter_angle_std,
                speed_std_ratio=args.speed_std_ratio,
                bs_spacing=args.bs_spacing,
                init_dist=args.init_dist,
            )
    if not args.training_only:
        for cfg in target_scenario_configs(args.num_scenarios):
            generate_scenarios_from_config(
                cfg,
                start_index=args.start_index,
                output_root=args.output_root,
                alpha=args.alpha,
                angle_std=args.angle_std,
                loiter_angle_std=args.loiter_angle_std,
                speed_std_ratio=args.speed_std_ratio,
                bs_spacing=args.bs_spacing,
                init_dist=args.init_dist,
            )


if __name__ == "__main__":
    main()

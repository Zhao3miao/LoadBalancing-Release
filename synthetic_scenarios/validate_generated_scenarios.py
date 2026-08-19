import argparse
import hashlib
from pathlib import Path

import numpy as np
import yaml

try:
    from synthetic_scenarios.generate_scenario import SERVER_REGIONS
except ModuleNotFoundError:
    from generate_scenario import SERVER_REGIONS


EXPECTED_DIRECTIONS = {
    "BS1_right_BS2_right": {1: 1, 2: 1},
    "BS2_left_BS3_left": {2: -1, 3: -1},
    "BS1_right_BS2_right_BS3_left": {1: 1, 2: 1, 3: -1},
    "BS1_right_BS2_loiter_BS3_left": {1: 1, 3: -1},
    "BS1_right_BS3_left": {1: 1, 3: -1},
}
TRAIN_SCENARIOS = ("BS1_right_BS2_right", "BS2_left_BS3_left")
TEST_SCENARIOS = (
    "BS1_right_BS2_loiter_BS3_left",
    "BS1_right_BS2_right_BS3_left",
    "BS1_right_BS3_left",
)


def load_yaml(path):
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def trajectory_array(device):
    return np.asarray(
        [frame["position"] for frame in device["trajectory"]],
        dtype=np.float64,
    )


def trajectory_digest(trajectory):
    return hashlib.sha256(np.ascontiguousarray(trajectory).tobytes()).hexdigest()


def validate(root):
    failures = []
    trajectory_sets = {}
    increment_sets = {}
    direction_values = {
        scenario: {server: [] for server in expected}
        for scenario, expected in EXPECTED_DIRECTIONS.items()
    }

    for scenario, expected in EXPECTED_DIRECTIONS.items():
        files = sorted((root / scenario).glob("*.yaml"))
        if len(files) != 10:
            failures.append(f"{scenario}: expected 10 YAML files, found {len(files)}")
            continue
        trajectory_sets[scenario] = set()
        increment_sets[scenario] = set()
        trajectory_count = 0
        for path in files:
            config = load_yaml(path)
            width = float(config["scene"]["width"])
            height = float(config["scene"]["height"])
            connections = {
                int(user): int(server)
                for user, server in config["initial_connections"].items()
            }
            for device in config["mobile_devices"]:
                user_id = int(device["id"])
                server_id = connections[user_id]
                positions = trajectory_array(device)
                if (
                    np.any(positions[:, 0] < 0.0)
                    or np.any(positions[:, 0] > width)
                    or np.any(positions[:, 1] < 0.0)
                    or np.any(positions[:, 1] > height)
                ):
                    failures.append(f"{path}: user {user_id} leaves the map")
                region = SERVER_REGIONS[server_id]
                x0, y0 = positions[0]
                if not (
                    region["x_range"][0] <= x0 <= region["x_range"][1]
                    and region["y_range"][0] <= y0 <= region["y_range"][1]
                ):
                    failures.append(
                        f"{path}: user {user_id} starts outside BS{server_id} region"
                    )
                trajectory_sets[scenario].add(trajectory_digest(positions))
                increment_sets[scenario].add(
                    trajectory_digest(np.diff(positions, axis=0))
                )
                trajectory_count += 1
                if server_id in expected:
                    direction_values[scenario][server_id].append(
                        float(positions[-1, 0] - positions[0, 0])
                    )
        if len(trajectory_sets[scenario]) != trajectory_count:
            failures.append(f"{scenario}: duplicate position trajectories within family")
        if len(increment_sets[scenario]) != trajectory_count:
            failures.append(f"{scenario}: duplicate motion increments within family")

    position_duplicate_count = 0
    increment_duplicate_count = 0
    for train_scenario in TRAIN_SCENARIOS:
        for test_scenario in TEST_SCENARIOS:
            position_duplicate_count += len(
                trajectory_sets.get(train_scenario, set())
                & trajectory_sets.get(test_scenario, set())
            )
            increment_duplicate_count += len(
                increment_sets.get(train_scenario, set())
                & increment_sets.get(test_scenario, set())
            )
    if position_duplicate_count:
        failures.append(
            f"Found {position_duplicate_count} exact train--test position trajectories"
        )
    if increment_duplicate_count:
        failures.append(
            f"Found {increment_duplicate_count} exact train--test motion increments"
        )

    direction_summary = {}
    for scenario, expected in EXPECTED_DIRECTIONS.items():
        direction_summary[scenario] = {}
        for server_id, sign in expected.items():
            values = direction_values[scenario][server_id]
            mean_displacement = float(np.mean(values)) if values else float("nan")
            direction_summary[scenario][server_id] = mean_displacement
            if not values or sign * mean_displacement <= 0.0:
                failures.append(
                    f"{scenario}: BS{server_id} mean x displacement "
                    f"{mean_displacement:.4f} has the wrong sign"
                )

    print(
        "Exact train--test position trajectory duplicates: "
        f"{position_duplicate_count}"
    )
    print(
        "Exact train--test motion-increment duplicates: "
        f"{increment_duplicate_count}"
    )
    for scenario, values in direction_summary.items():
        rendered = ", ".join(
            f"BS{server}={mean:+.3f}m" for server, mean in sorted(values.items())
        )
        print(f"{scenario}: {rendered}")
    if failures:
        raise ValueError("Scenario validation failed:\n- " + "\n- ".join(failures))
    print("Scenario validation passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario_root",
        type=Path,
        default=Path(__file__).resolve().parent / "scenarios",
    )
    args = parser.parse_args()
    validate(args.scenario_root)


if __name__ == "__main__":
    main()

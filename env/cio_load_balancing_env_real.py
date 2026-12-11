import gym
import numpy as np

import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.collections import LineCollection
from collections import deque
import math
import os
from env.factored_mlb import FactoredMLBMixin


plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "stix"

class CIOLoadBalancingEnv(FactoredMLBMixin, gym.Env):
    def __init__(self, config):
        super(CIOLoadBalancingEnv, self).__init__()

        self.config = config

        self.scene_width = self.config["scene"]["width"]
        self.scene_height = self.config["scene"]["height"]
        self.total_time = self.config["scene"]["total_steps"]
        self.current_time = 0

        self.base_stations = self.config["base_stations"]
        self.mobile_devices = self.config["mobile_devices"]

        # COST Hata model parameters
        self.f_c = 2000  # Carrier frequency (MHz)
        self.h_b = 30  # Base station antenna height (m)
        self.h_m = 1.5  # UE antenna height (m)
        self.P_tx_dBm = 20  # eNodeB transmit power (dBm)
        self.G_tx = 14  # Base station antenna gain (dBi) - typical value
        self.G_rx = 0  # UE antenna gain (dBi)
        self.cable_loss = 2  # Cable loss (dB) - typical value

        # Initialize CIO matrix (CIO values between base stations)
        self.cio_matrix = {}
        for i, bs_i in enumerate(self.base_stations):
            for j, bs_j in enumerate(self.base_stations):
                if i != j:
                    self.cio_matrix[(bs_i["id"], bs_j["id"])] = 0  # Initial CIO is 0

        self._configure_factored_spaces()
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.state_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1, high=1, shape=(self.action_dim,), dtype=np.float32
        )

        self.fig = None
        self.ax = None
        self.sidebar_ax = None
        self.rendering = False

        self.save_animation_path = self.config.get("save_animation_path", None)
        self.frames = []  # Store animation frames

        self.osm_file_path = self.config.get("osm_file_path", "load_balancing/map.osm")
        self.osm_graph = None
        self.road_nodes = None
        self.road_edges = None
        self.road_segments = []
        self.map_loaded = False

        self.throughput_history = deque(maxlen=100)
        self.fairness_history = deque(maxlen=100)
        self.blocking_history = deque(maxlen=100)
        self.average_load_history = deque(maxlen=100)

        self.device_trajectories = {}
        for device in self.mobile_devices:
            self.device_trajectories[device["id"]] = deque(maxlen=50)

        self.reset()

    def reset(self):
        self.current_time = 0
        self.throughput_history.clear()
        self.fairness_history.clear()
        self.blocking_history.clear()
        self._reset_transition_metrics()

        for device in self.mobile_devices:
            device["current_position"] = device["trajectory"][0]["position"]
            device["connected_bs"] = None
            device["rsrp_measurements"] = {}
            device["recent_handover"] = 0.0
            device["previous_connected_bs_id"] = None

        for bs in self.base_stations:
            bs["connected_devices"] = []
            bs["load"] = 0
            bs["throughput"] = 0
            bs["resource_utilization"] = 0
            bs["offered_load"] = 0
            bs["served_utilization"] = 0
            bs["required_prbs"] = 0
            bs["mcs_distribution"] = [0] * 10

        for key in self.cio_matrix:
            self.cio_matrix[key] = 0

        initial_connections = self.config.get("initial_connections", {})

        if initial_connections:
            for device_id, bs_id in initial_connections.items():
                device = next(
                    (d for d in self.mobile_devices if d["id"] == device_id), None
                )
                bs = next((b for b in self.base_stations if b["id"] == bs_id), None)

                if device and bs:
                    device["connected_bs"] = bs
                    bs["connected_devices"].append(device)
        else:
            scene_center = (self.scene_width / 2, self.scene_height / 2)
            middle_bs = None
            min_distance = float("inf")

            for bs in self.base_stations:
                bs_position = bs["position"]
                distance = math.sqrt(
                    (bs_position[0] - scene_center[0]) ** 2
                    + (bs_position[1] - scene_center[1]) ** 2
                )
                if distance < min_distance:
                    min_distance = distance
                    middle_bs = bs

            if middle_bs is not None:
                for device in self.mobile_devices:
                    device["connected_bs"] = middle_bs
                    middle_bs["connected_devices"].append(device)

        self._measure_rsrp()

        self._calculate_load()
        throughput = self._calculate_throughput()
        fairness = self._calculate_fairness()
        blocking = self._calculate_blocking()

        current_average_load = np.mean(
            [bs["resource_utilization"] for bs in self.base_stations]
        )
        self.average_load_history.append(current_average_load)

        self.throughput_history.append(throughput)
        self.fairness_history.append(fairness)
        self.blocking_history.append(blocking)

        for device in self.mobile_devices:
            self.device_trajectories[device["id"]].append(device["current_position"])
        return self._get_observation(), {}

    def step(self, action):
        old_cio_matrix = self.cio_matrix.copy()
        self._apply_cio_action(action)
        self.current_time += 1
        self._update_device_positions()
        self._measure_rsrp()
        self.last_handover_baseline, self.last_pingpong_baseline = self._get_hypothetical_connections(old_cio_matrix)
        self._update_connections()
        self._calculate_load()

        throughput = self._calculate_throughput()
        fairness = self._calculate_fairness()
        blocking = self._calculate_blocking()

        loads = [bs["resource_utilization"] for bs in self.base_stations]
        load_balance = -np.std(loads) if loads else 0
        reward = self._calculate_reward(throughput, fairness, blocking)

        done = self.current_time >= self.total_time

        self.throughput_history.append(throughput)
        self.fairness_history.append(fairness)
        self.blocking_history.append(blocking)
        self.average_load_history.append(-load_balance)

        for device in self.mobile_devices:
            self.device_trajectories[device["id"]].append(device["current_position"])

        info = {
            "throughput": throughput,
            "fairness": fairness,
            "blocking": blocking,
            "load_balance": load_balance,
            "non_blocked": 1 - blocking,
            "handover_count": self.last_handover_count,
            "pingpong_count": self.last_pingpong_count,
            "cio_change": self.last_cio_change_magnitude,
            "cell_loads": np.array(loads, dtype=np.float32),
            "offered_loads": np.array(loads, dtype=np.float32),
            "served_utilizations": np.array(
                [bs.get("served_utilization", 0.0) for bs in self.base_stations],
                dtype=np.float32,
            ),
            "required_prbs": np.array(
                [bs.get("required_prbs", 0) for bs in self.base_stations],
                dtype=np.float32,
            ),
            "total_prbs": self._total_prbs(),
            "serving_cell_ids": self._get_serving_cell_ids(),
            "rsrp_matrix": self._get_rsrp_matrix(),
        }

        return self._get_observation(), reward, done, False, info

    def _get_observation(self):
        return self._build_observation()

    def _update_device_positions(self):
        for device in self.mobile_devices:
            for point in device["trajectory"]:
                if point["step"] == self.current_time:
                    device["current_position"] = point["position"]
                    break

    def _calculate_path_loss_cost_hata(self, distance_m):
        """
        Calculate COST231-Hata path loss (applicable to 1500-2000 MHz)
        L = 46.3 + 33.9*log10(f) - 13.82*log10(h_b) - a(h_m) + (44.9 - 6.55*log10(h_b))*log10(d) + C_m

        Where:
        f: frequency (MHz)
        h_b: base station height (m)
        h_m: mobile station height (m)
        d: distance (km)
        C_m: city center correction factor (0 dB for medium city, 3 dB for metropolitan)
        a(h_m): mobile station antenna height correction factor
        """
        d_km = max(distance_m / 1000.0, 0.02)

        f = self.f_c
        a_hm = (1.1 * math.log10(f) - 0.7) * self.h_m - (1.56 * math.log10(f) - 0.8)
        C_m = 0

        loss = (
            46.3
            + 33.9 * math.log10(f)
            - 13.82 * math.log10(self.h_b)
            - a_hm
            + (44.9 - 6.55 * math.log10(self.h_b)) * math.log10(d_km)
            + C_m
        )

        return loss

    def _measure_rsrp(self):
        for device in self.mobile_devices:
            device["rsrp_measurements"] = {}
            for bs in self.base_stations:
                distance = math.sqrt(
                    (device["current_position"][0] - bs["position"][0]) ** 2
                    + (device["current_position"][1] - bs["position"][1]) ** 2
                )

                path_loss = self._calculate_path_loss_cost_hata(distance)
                rsrp = (
                    self.P_tx_dBm + self.G_tx + self.G_rx - path_loss - self.cable_loss
                )

                device["rsrp_measurements"][bs["id"]] = rsrp

    def _update_connections(self):
        self.last_handover_count = 0
        self.last_pingpong_count = 0
        for device in self.mobile_devices:
            device["recent_handover"] = 0.0

        for device in self.mobile_devices:
            best_bs = None
            best_score = -np.inf

            current_bs = device["connected_bs"]

            hysteresis_enabled = self.config.get("hysteresis_config", {}).get(
                "enabled", True
            )
            hysteresis_value = self.config.get("hysteresis_config", {}).get(
                "value", 2.0
            )

            for bs in self.base_stations:
                rsrp = device["rsrp_measurements"][bs["id"]]

                if current_bs is not None and current_bs["id"] != bs["id"]:
                    cio = (
                        self.cio_matrix[(current_bs["id"], bs["id"])]
                        - self.cio_matrix[(bs["id"], current_bs["id"])]
                    )
                else:
                    cio = 0

                score = rsrp + cio

                if (
                    hysteresis_enabled
                    and current_bs is not None
                    and bs["id"] == current_bs["id"]
                ):
                    score += hysteresis_value

                if score > best_score:
                    best_score = score
                    best_bs = bs

            current_bs_id = current_bs["id"] if current_bs is not None else None
            best_bs_id = best_bs["id"] if best_bs is not None else None

            if current_bs_id != best_bs_id:
                self.last_handover_count += 1
                device["recent_handover"] = 1.0
                if device.get("previous_connected_bs_id") == best_bs_id:
                    self.last_pingpong_count += 1

                if current_bs is not None and device in current_bs["connected_devices"]:
                    current_bs["connected_devices"].remove(device)
                device["previous_connected_bs_id"] = current_bs_id
                device["connected_bs"] = best_bs
                if best_bs is not None:
                    best_bs["connected_devices"].append(device)

    def _calculate_load(self):
        total_prbs = self._total_prbs()
        user_demand_bps = self._user_demand_bps()
        prb_bandwidth = self._prb_bandwidth()

        for bs in self.base_stations:
            bs["throughput"] = 0.0
            bs["mcs_distribution"] = [0] * 10
            current_bs_prb_usage = 0

            for device in bs["connected_devices"]:
                rsrp = device["rsrp_measurements"].get(bs["id"], -120)
                min_rsrp, max_rsrp = -110, -65
                if rsrp >= max_rsrp:
                    mcs_index = 9
                elif rsrp <= min_rsrp:
                    mcs_index = 0
                else:
                    mcs_index = int(9 * (rsrp - min_rsrp) / (max_rsrp - min_rsrp))
                bs["mcs_distribution"][mcs_index] += 1
                spectral_efficiency = 0.5 + mcs_index * 0.5
                rate_per_prb = spectral_efficiency * prb_bandwidth
                required_prbs = (
                    math.ceil(user_demand_bps / rate_per_prb)
                    if rate_per_prb > 0
                    else total_prbs
                )
                current_bs_prb_usage += required_prbs
                device["required_prbs"] = required_prbs
                device["rate_per_prb"] = rate_per_prb

            offered_load = current_bs_prb_usage / total_prbs
            bs["required_prbs"] = current_bs_prb_usage
            bs["offered_load"] = offered_load
            bs["served_utilization"] = min(offered_load, 1.0)
            # Keep the legacy field as offered load so observations and rewards
            # preserve overload severity instead of clipping it at one.
            bs["resource_utilization"] = offered_load
            bs["load"] = offered_load

            scaling_factor = min(1.0, total_prbs / current_bs_prb_usage) if current_bs_prb_usage else 1.0
            for device in bs["connected_devices"]:
                achieved_rate = min(
                    user_demand_bps,
                    device["required_prbs"] * scaling_factor * device["rate_per_prb"],
                )
                device["achieved_rate"] = achieved_rate
                bs["throughput"] += achieved_rate

    def _calculate_throughput(self):
        throughput = 0
        for bs in self.base_stations:
            throughput += bs["throughput"]
        return throughput

    def _calculate_fairness(self):
        throughputs = [
            bs["throughput"] for bs in self.base_stations if bs["throughput"] > 0
        ]
        if len(throughputs) == 0:
            return 1
        return sum(throughputs) ** 2 / (
            len(throughputs) * sum(t**2 for t in throughputs)
        )

    def _calculate_blocking(self):
        blocked_bps = self._blocked_bps()
        blocked = sum(
            1
            for device in self.mobile_devices
            if device.get("connected_bs") is None
            or device.get("achieved_rate", 0.0) < blocked_bps
        )
        return blocked / len(self.mobile_devices) if self.mobile_devices else 0.0

    def _calculate_reward(self, throughput, fairness, blocking):
        reward_type = self.config.get("reward_config", {}).get(
            "type", "structured_mlb"
        )

        if reward_type == "throughput":
            max_throughput_per_bs = self._max_throughput_per_bs()
            max_possible_throughput = self.num_base_stations * max_throughput_per_bs
            if max_possible_throughput > 0:
                normalized_throughput = throughput / max_possible_throughput
            else:
                normalized_throughput = 0
            return normalized_throughput
        elif reward_type == "non_blocked":
            return 1 - blocking
        elif reward_type == "load_balance":
            loads = [bs["resource_utilization"] for bs in self.base_stations]
            return -np.std(loads)
        elif reward_type in ("structured_mlb", "mlb_structured", "structured_mlb_tp"):
            return self._structured_mlb_reward(throughput, blocking)
        elif reward_type == "structured_mlb_cf_debiased":
            return self._structured_mlb_reward(throughput, blocking, use_cf_debias=True)
        elif reward_type == "throughput_and_balance":
            max_throughput_per_bs = self._max_throughput_per_bs()
            max_possible_throughput = self.num_base_stations * max_throughput_per_bs
            if max_possible_throughput > 0:
                normalized_throughput = throughput / max_possible_throughput
            else:
                normalized_throughput = 0

            loads = [bs["resource_utilization"] for bs in self.base_stations]
            load_std = np.std(loads) if loads else 0
            load_balance_reward = 1 - load_std

            return normalized_throughput + load_balance_reward
        else:
            alpha = self.config["reward_config"].get("alpha", 0.5)
            beta = self.config["reward_config"].get("beta", 0.3)
            gamma = self.config["reward_config"].get("gamma", 0.2)
            return alpha * throughput + beta * fairness - gamma * blocking

    def _load_osm_map(self):
        """Load OSM map data and convert to metric coordinate system"""
        if self.map_loaded:
            return

        try:
            import osmnx as ox

            print("Loading OSM map data...")
            self.osm_graph = ox.graph_from_xml(self.osm_file_path)
            self.road_nodes, self.road_edges = ox.graph_to_gdfs(self.osm_graph)

            self._convert_osm_to_meters()
            self.road_segments = [list(geometry.coords) for geometry in self.road_edges.geometry
                                  if hasattr(geometry, "coords")]

            self.map_loaded = True
            print(
                f"OSM map loaded: {len(self.road_nodes)} road nodes, {len(self.road_edges)} road edges"
            )
        except Exception as e:
            print(f"Error loading OSM map: {e}")
            self.map_loaded = False

    def _convert_osm_to_meters(self):
        """Convert OSM map latitude/longitude coordinates to metric coordinate system"""
        min_lon = self.road_nodes.geometry.x.min()
        min_lat = self.road_nodes.geometry.y.min()
        max_lon = self.road_nodes.geometry.x.max()
        max_lat = self.road_nodes.geometry.y.max()

        center_lat = (min_lat + max_lat) / 2

        earth_radius = 6371000.0

        def lon_to_meters(lon):
            lon_diff_rad = math.radians(lon - min_lon)
            return lon_diff_rad * earth_radius * math.cos(math.radians(center_lat))

        def lat_to_meters(lat):
            lat_diff_rad = math.radians(lat - min_lat)
            return lat_diff_rad * earth_radius

        for node_id, node_data in self.road_nodes.iterrows():
            lon = node_data.geometry.x
            lat = node_data.geometry.y
            x_meters = lon_to_meters(lon)
            y_meters = lat_to_meters(lat)
            from shapely.geometry import Point

            self.road_nodes.at[node_id, "geometry"] = Point(x_meters, y_meters)

        for edge_id, edge_data in self.road_edges.iterrows():
            if hasattr(edge_data.geometry, "coords"):
                coords = list(edge_data.geometry.coords)
                converted_coords = []
                for lon, lat in coords:
                    x_meters = lon_to_meters(lon)
                    y_meters = lat_to_meters(lat)
                    converted_coords.append((x_meters, y_meters))
                from shapely.geometry import LineString

                self.road_edges.at[edge_id, "geometry"] = LineString(converted_coords)

        print("OSM map coordinates converted to metric coordinate system")

    def render(self, mode="human"):
        if self.fig is None:
            aspect_ratio = self.scene_width / self.scene_height
            base_height = 10
            calculated_width = base_height * aspect_ratio
            max_width = 20
            min_width = 8
            map_width = max(min(calculated_width, max_width), min_width)
            sidebar_width = 2.7
            self.fig, (self.ax, self.sidebar_ax) = plt.subplots(
                ncols=2, figsize=(map_width + sidebar_width, base_height),
                gridspec_kw={"width_ratios": (map_width, sidebar_width), "wspace": 0.04},
            )
            self.fig.subplots_adjust(left=0.07, right=0.97, bottom=0.07, top=0.94)
            self.rendering = True

        self.ax.clear()
        self.sidebar_ax.clear()
        self.sidebar_ax.set_axis_off()

        if not self.map_loaded:
            self._load_osm_map()

        if self.map_loaded:
            roads = LineCollection(self.road_segments, colors="gray", linewidths=0.5, alpha=0.7)
            self.ax.add_collection(roads, autolim=False)
        min_x = 0
        max_x = self.scene_width
        min_y = 0
        max_y = self.scene_height
        self.ax.set_xlim(min_x, max_x)
        self.ax.set_ylim(min_y, max_y)
        self.ax.set_aspect("equal", anchor="E")
        self.ax.set_title(
            f"Real Scenario CIO Load Balancing - Step: {self.current_time}", fontsize=16
        )

        for bs in self.base_stations:
            self.ax.plot(
                bs["position"][0],
                bs["position"][1],
                "s",
                color="red",
                markersize=12,
                markeredgecolor="darkred",
                markeredgewidth=2,
            )
            self.ax.text(
                bs["position"][0],
                bs["position"][1] + 0.5,
                f"BS{bs['id']}",
                ha="center",
                va="bottom",
                fontsize=9,
                bbox=dict(facecolor="white", alpha=0.8, boxstyle="round,pad=0.3"),
            )

        colors = [
            "blue",
            "orange",
            "purple",
            "brown",
            "pink",
            "olive",
            "cyan",
            "magenta",
        ]
        for i, device in enumerate(self.mobile_devices):
            device_id = device["id"]
            if len(self.device_trajectories[device_id]) > 1:
                trajectory = list(self.device_trajectories[device_id])
                x_coords = [pos[0] for pos in trajectory]
                y_coords = [pos[1] for pos in trajectory]
                color = colors[i % len(colors)]
                self.ax.plot(
                    x_coords, y_coords, "-", color=color, alpha=0.7, linewidth=2
                )

        for device in self.mobile_devices:
            color = "green" if device["connected_bs"] is not None else "gray"
            self.ax.plot(
                device["current_position"][0],
                device["current_position"][1],
                "o",
                color=color,
                markersize=10,
                markeredgecolor="black",
                markeredgewidth=1,
            )
            # self.ax.text(
            #     device["current_position"][0],
            #     device["current_position"][1] + 0.5,
            #     f"D{device['id']}",
            #     ha="center",
            #     va="bottom",
            #     fontsize=8,
            #     bbox=dict(facecolor="white", alpha=0.8, boxstyle="round,pad=0.2"),
            # )

        for device in self.mobile_devices:
            if device["connected_bs"] is not None:
                bs_pos = device["connected_bs"]["position"]
                dev_pos = device["current_position"]
                self.ax.plot(
                    [bs_pos[0], dev_pos[0]],
                    [bs_pos[1], dev_pos[1]],
                    color="blue",
                    alpha=0.4,
                    linewidth=1,
                )

        legend_elements = [
            plt.Line2D(
                [0],
                [0],
                marker="s",
                color="w",
                markerfacecolor="red",
                markersize=10,
                label="Base Station",
            ),
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor="green",
                markersize=8,
                label="User Devices",
            ),
        ]

        current_throughput = (
            self.throughput_history[-1] if self.throughput_history else 0
        )
        current_fairness = self.fairness_history[-1] if self.fairness_history else 0
        current_blocking = self.blocking_history[-1] if self.blocking_history else 0
        current_load_std = np.std([bs["resource_utilization"] for bs in self.base_stations])

        load_info = "Loads:\n"
        for bs in self.base_stations:
            load_percentage = bs["resource_utilization"]
            num_devices = len(bs["connected_devices"])
            load_info += f"BS{bs['id']}: {load_percentage:.2f} ({num_devices} users)\n"

        performance_text = (
            f"Performance Metrics:\n"
            f"Throughput: {current_throughput / 1e6:.2f} Mbps\n"
            f"Fairness: {current_fairness:.2f}\n"
            f"Blocking: {current_blocking:.2f}\n"
            f"Load Std: {current_load_std:.2f}\n"
            f"\n{load_info}"
        )

        self.sidebar_ax.text(
            0.05,
            0.86,
            performance_text,
            transform=self.sidebar_ax.transAxes,
            fontsize=11,
            bbox=dict(facecolor="white", alpha=0.9, boxstyle="round,pad=0.5"),
            verticalalignment="top",
            horizontalalignment="left",
            linespacing=1.4,
        )

        bs_ids = sorted([bs["id"] for bs in self.base_stations])
        cio_matrix_str = "CIO Matrix (dB):\n"

        header = "     " + " ".join([f"BS{id:>4}" for id in bs_ids]) + "\n"
        cio_matrix_str += header

        for i, id_i in enumerate(bs_ids):
            row = f"BS{id_i} "
            for j, id_j in enumerate(bs_ids):
                if i == j:
                    value = 0.0
                else:
                    value = self.cio_matrix.get((id_i, id_j), 0.0)
                row += f"{value:6.2f} "
            cio_matrix_str += row + "\n"

        self.sidebar_ax.text(
            0.05,
            0.56,
            cio_matrix_str,
            transform=self.sidebar_ax.transAxes,
            fontsize=9,
            bbox=dict(facecolor="lightblue", alpha=0.8, boxstyle="round,pad=0.5"),
            verticalalignment="top",
            horizontalalignment="left",
            linespacing=1.2,
            fontfamily="monospace",
        )

        self.sidebar_ax.legend(
            handles=legend_elements,
            loc="upper left",
            bbox_to_anchor=(0.02, 1),
            borderaxespad=0,
            fancybox=True,
            shadow=True,
            fontsize=10,
            ncol=1,
        )

        self.fig.canvas.draw()
        if self.save_animation_path:
            frame = np.array(self.fig.canvas.renderer.buffer_rgba())
            self.frames.append(frame)

        if mode == "human":
            plt.pause(0.01)
            try:
                input("Press Enter to continue...")
            except (EOFError, KeyboardInterrupt):
                pass

    def close(self):
        if self.save_animation_path and self.frames:
            self._save_animation()

        if self.rendering:
            plt.close(self.fig)
            self.rendering = False

    def _save_animation(self):
        """Save animation as GIF file"""
        if not self.frames:
            print("No frames to save")
            return

        try:
            os.makedirs(os.path.dirname(self.save_animation_path), exist_ok=True)

            from PIL import Image

            pil_images = []
            for frame in self.frames:
                img = Image.fromarray(frame).convert("RGB")
                pil_images.append(img)

            if pil_images:
                pil_images[0].save(
                    self.save_animation_path,
                    save_all=True,
                    append_images=pil_images[1:],
                    duration=200,
                    loop=0,
                )
                print(f"Animation saved to: {self.save_animation_path}")

        except Exception as e:
            print(f"Error saving animation: {e}")

    def save_animation_at_end(self):
        """Call this method at the end of the environment to save animation"""
        if self.save_animation_path and self.frames:
            self._save_animation()

    def __call__(self):
        return self

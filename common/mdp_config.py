import copy


STRUCTURED_OBSERVATION_COMPONENTS = ["rsrp", "cio", "association"]

def add_mdp_override_args(parser):
    parser.add_argument("--total_prbs", type=int, default=50)
    parser.add_argument("--prb_bandwidth", type=float, default=180000.0)
    parser.add_argument("--user_demand_bps", type=float, default=2000000.0)
    parser.add_argument("--delta_scale", type=float, default=0.5)
    parser.add_argument(
        "--reward_type",
        choices=["structured_mlb", "structured_mlb_tp"],
        default="structured_mlb",
        help="Use the original reward or the reward with a throughput shortfall penalty.",
    )
    parser.add_argument("--load_weight", type=float, default=1.0)
    parser.add_argument("--shortfall_weight", type=float, default=None)
    parser.add_argument("--handover_weight", type=float, default=1.0)


def apply_mdp_overrides(config, args):
    config = copy.deepcopy(config)

    radio_config = config.setdefault("radio_config", {})
    radio_config["total_prbs"] = getattr(args, "total_prbs", 50)
    radio_config["prb_bandwidth"] = getattr(args, "prb_bandwidth", 180000.0)
    radio_config["user_demand_bps"] = getattr(args, "user_demand_bps", 1024000.0)

    observation_type = getattr(args, "observation_type", "structured")
    if observation_type != "config":
        if observation_type == "rsrp":
            config["observation_config"] = {"type": "rsrp"}
        elif observation_type == "structured":
            config["observation_config"] = {
                "type": "factored",
                "components": STRUCTURED_OBSERVATION_COMPONENTS,
            }
        else:
            config["observation_config"] = {"type": "factored"}

    action_mode = getattr(args, "action_mode", "delta")
    if action_mode != "config":
        action_config = config.setdefault("action_config", {})
        action_config["mode"] = action_mode
        if action_mode == "delta":
            action_config["delta_scale"] = getattr(args, "delta_scale", 0.5)

    reward_type = getattr(args, "reward_type", "structured_mlb")
    if reward_type != "config":
        reward_config = config.setdefault("reward_config", {})
        if reward_type in ("structured_mlb", "structured_mlb_tp", "mlb_structured", "structured_mlb_cf_debiased"):
            for obsolete_key in (
                "throughput_weight",
                "blocking_weight",
                "pingpong_weight",
                "cio_change_weight",
            ):
                reward_config.pop(obsolete_key, None)
            default_shortfall = 1.0 if reward_type == "structured_mlb_tp" else 0.0
            shortfall_weight = getattr(args, "shortfall_weight", None)
            if shortfall_weight is None:
                shortfall_weight = default_shortfall
            reward_config.update(
                {
                    "type": reward_type,
                    "load_weight": getattr(args, "load_weight", 1.0),
                    "shortfall_weight": float(shortfall_weight),
                    "handover_weight": getattr(args, "handover_weight", 1.0),
                }
            )
        else:
            reward_config["type"] = reward_type

    return config

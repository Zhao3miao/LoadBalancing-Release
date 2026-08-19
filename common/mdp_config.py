import copy


STRUCTURED_OBSERVATION_COMPONENTS = ["rsrp", "cio", "association"]
DEFAULT_TOTAL_PRBS = 50
DEFAULT_PRB_BANDWIDTH = 180000.0
DEFAULT_USER_DEMAND_BPS = 1024000.0
DEFAULT_OBSERVATION_TYPE = "structured"
DEFAULT_ACTION_MODE = "delta"
DEFAULT_DELTA_SCALE = 0.5
DEFAULT_REWARD_TYPE = "structured_mlb"
DEFAULT_LOAD_WEIGHT = 1.0
DEFAULT_HANDOVER_WEIGHT = 1.0

STRUCTURED_REWARD_DEFAULTS = {
    "type": DEFAULT_REWARD_TYPE,
    "load_weight": DEFAULT_LOAD_WEIGHT,
    "handover_weight": DEFAULT_HANDOVER_WEIGHT,
}


def add_mdp_override_args(parser):
    parser.add_argument("--total_prbs", type=int, default=DEFAULT_TOTAL_PRBS)
    parser.add_argument(
        "--prb_bandwidth", type=float, default=DEFAULT_PRB_BANDWIDTH
    )
    parser.add_argument(
        "--user_demand_bps", type=float, default=DEFAULT_USER_DEMAND_BPS
    )
    parser.add_argument(
        "--observation_type",
        choices=["structured", "factored", "rsrp", "config"],
        default=DEFAULT_OBSERVATION_TYPE,
        help="Observation override. structured = RSRP + CIO + association.",
    )
    parser.add_argument(
        "--action_mode",
        choices=["delta", "absolute", "config"],
        default=DEFAULT_ACTION_MODE,
        help="CIO action semantics. delta applies incremental CIO updates.",
    )
    parser.add_argument("--delta_scale", type=float, default=DEFAULT_DELTA_SCALE)
    parser.add_argument(
        "--reward_type",
        choices=[
            "structured_mlb",
            "mlb_structured",
            "structured_mlb_cf_debiased",
            "load_balance",
            "throughput",
            "throughput_and_balance",
            "non_blocked",
            "config",
        ],
        default=DEFAULT_REWARD_TYPE,
        help="Reward override. structured_mlb is the new MDP default.",
    )
    parser.add_argument("--load_weight", type=float, default=DEFAULT_LOAD_WEIGHT)
    parser.add_argument(
        "--handover_weight", type=float, default=DEFAULT_HANDOVER_WEIGHT
    )
    parser.add_argument("--throughput_weight", type=float, default=None)
    parser.add_argument("--blocking_weight", type=float, default=None)
    parser.add_argument("--pingpong_weight", type=float, default=None)
    parser.add_argument("--cio_change_weight", type=float, default=None)


def apply_mdp_overrides(config, args):
    config = copy.deepcopy(config)

    radio_config = config.setdefault("radio_config", {})
    radio_config["total_prbs"] = getattr(
        args, "total_prbs", DEFAULT_TOTAL_PRBS
    )
    radio_config["prb_bandwidth"] = getattr(
        args, "prb_bandwidth", DEFAULT_PRB_BANDWIDTH
    )
    radio_config["user_demand_bps"] = getattr(
        args, "user_demand_bps", DEFAULT_USER_DEMAND_BPS
    )

    observation_type = getattr(
        args, "observation_type", DEFAULT_OBSERVATION_TYPE
    )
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

    action_mode = getattr(args, "action_mode", DEFAULT_ACTION_MODE)
    if action_mode != "config":
        action_config = config.setdefault("action_config", {})
        action_config["mode"] = action_mode
        if action_mode == "delta":
            action_config["delta_scale"] = getattr(
                args, "delta_scale", DEFAULT_DELTA_SCALE
            )

    reward_type = getattr(args, "reward_type", DEFAULT_REWARD_TYPE)
    if reward_type != "config":
        reward_config = config.setdefault("reward_config", {})
        if reward_type in ("structured_mlb", "mlb_structured", "structured_mlb_cf_debiased"):
            for obsolete_key in (
                "throughput_weight",
                "blocking_weight",
                "pingpong_weight",
                "cio_change_weight",
            ):
                reward_config.pop(obsolete_key, None)
            reward_config.update(
                {
                    "type": reward_type,
                    "load_weight": getattr(
                        args, "load_weight", DEFAULT_LOAD_WEIGHT
                    ),
                    "handover_weight": getattr(
                        args, "handover_weight", DEFAULT_HANDOVER_WEIGHT
                    ),
                }
            )
        else:
            reward_config["type"] = reward_type

    return config

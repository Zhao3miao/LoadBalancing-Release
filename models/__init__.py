"""Model registry for SG-SAC and all offline RL baselines."""

from models.awac import AWACModel
from models.bc import BCModel
from models.cql import CQLModel
from models.iql import IQLModel
from models.sac import SACModel
from models.sg_sac import DEFAULT_MODULATION_DROPOUT, SGSACModel
from models.td3bc import TD3BCModel


METHODS = (
    "sg_sac",
    "mlp_sac",
    "shared_gru_sac",
    "set_sac",
    "set_bc",
    "set_iql",
    "set_awac",
    "set_cql",
    "set_td3bc",
)


def build_model(method, *, flat_actor=False, mlp_actor=False, flat_assoc=False, set_critic=False,
                modulation_dropout=DEFAULT_MODULATION_DROPOUT, seed=None):
    """Instantiate the standalone model corresponding to a canonical paper method name."""
    if method == "sg_sac":
        return SGSACModel(flat_actor=flat_actor, mlp_actor=mlp_actor, flat_assoc=flat_assoc, set_critic=set_critic,
                          modulation_dropout=modulation_dropout, seed=seed)
    if method == "mlp_sac":
        return SACModel(encoder="mlp")
    if method == "shared_gru_sac":
        return SACModel(encoder="shared_gru")
    if method == "set_sac":
        return SACModel(encoder="set")
    if method == "set_bc":
        return BCModel()
    if method == "set_iql":
        return IQLModel()
    if method == "set_awac":
        return AWACModel()
    if method == "set_cql":
        return CQLModel()
    if method == "set_td3bc":
        return TD3BCModel()
    raise ValueError(f"Unknown method: {method!r}")

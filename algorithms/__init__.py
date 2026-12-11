"""Training algorithm registry."""

from algorithms.awac import train_awac
from algorithms.bc import train_bc
from algorithms.cql import train_cql
from algorithms.iql import train_iql
from algorithms.sac import train_sac
from algorithms.sg_sac import train_sg_sac
from algorithms.td3bc import train_td3bc


TRAINERS = {
    "sg_sac": train_sg_sac,
    "mlp_sac": train_sac,
    "shared_gru_sac": train_sac,
    "set_sac": train_sac,
    "set_bc": train_bc,
    "set_iql": train_iql,
    "set_awac": train_awac,
    "set_cql": train_cql,
    "set_td3bc": train_td3bc,
}

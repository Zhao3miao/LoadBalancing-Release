"""Restore policies saved by the training and fine-tuning entry points."""

import inspect

import torch

from models import DEFAULT_MODULATION_DROPOUT, build_model
from models.components import flatten_grus


def load_checkpoint(path, device="cpu"):
    """Return the evaluation model, observation statistics, and run manifest."""
    # Training checkpoints contain NumPy observation statistics.
    options = {"weights_only": False} if "weights_only" in inspect.signature(torch.load).parameters else {}
    saved = torch.load(path, map_location=device, **options)
    if "model" not in saved:
        raise ValueError(f"{path} must contain a checkpoint saved in the current training format")

    manifest = saved["manifest"]
    method = manifest["method"]
    model = build_model(
        method,
        flat_actor=manifest.get("flat_actor", False),
        mlp_actor=manifest.get("mlp_actor", False),
        flat_assoc=manifest.get("flat_assoc", False),
        set_critic=manifest.get("set_critic", False),
        modulation_dropout=manifest.get("modulation_dropout", DEFAULT_MODULATION_DROPOUT),
    ).to(device)
    model.load_state_dict(saved["model"], strict=True)
    flatten_grus(model)
    return model.eval(), saved["mean"], saved["std"], manifest

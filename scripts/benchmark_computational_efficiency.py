import argparse
import csv
import gc
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.bipartite_gnn_sac_agent import BipartiteGNNActor
from common.mobility_history import mobility_history_observation_dim
from common.gru_history_sac_agent import GRUHistoryActor
from common.mlp_sac_agent import Actor as MLPActor
from common.observation_history import make_observation_history_spec
from common.structured_sac_agent import StructuredSACActor
from common.transformer_sac_agent import TransformerSACActor


METHOD_ORDER = (
    "mlp_sac",
    "gru_sac",
    "transformer_sac",
    "bipartite_gnn_sac",
    "sg_sac",
)

METHOD_LABELS = {
    "mlp_sac": "MLP-SAC",
    "gru_sac": "GRU-SAC",
    "transformer_sac": "Transformer-SAC",
    "bipartite_gnn_sac": "Bipartite-GNN SAC",
    "sg_sac": "SG-SAC",
}


class DeterministicDecision(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, observation):
        mean, _ = self.actor(observation)
        return torch.tanh(mean)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Benchmark device; auto selects CUDA when available.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHOD_ORDER,
        default=list(METHOD_ORDER),
        help="Actor architectures to benchmark.",
    )
    parser.add_argument(
        "--base-obs-dim",
        type=int,
        default=306,
        help="Current structured observation dimension (paper setting: 306).",
    )
    parser.add_argument(
        "--action-dim",
        type=int,
        default=6,
        help="Joint action dimension (paper setting: six directed links).",
    )
    parser.add_argument(
        "--history-length",
        type=int,
        default=8,
        help="History length used by GRU-SAC, Transformer-SAC, and SG-SAC.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=500,
        help="Number of unmeasured warm-up decisions per method.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5000,
        help="Approximate total measured decisions per method.",
    )
    parser.add_argument(
        "--latency-samples",
        type=int,
        default=100,
        help="Number of timing blocks used to estimate median and P95 latency.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "computational_efficiency",
    )
    parser.add_argument(
        "--stdout-only",
        action="store_true",
        help="Print the Markdown table without creating output files.",
    )
    return parser


def resolve_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def validate_args(parser, args):
    if args.base_obs_dim <= 0 or args.action_dim <= 0:
        parser.error("observation and action dimensions must be positive")
    if args.history_length <= 0:
        parser.error("--history-length must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.repeats <= 0 or args.latency_samples <= 0:
        parser.error("--repeats and --latency-samples must be positive")


def make_history_input(base_observation, history_length):
    batch_size, base_obs_dim = base_observation.shape
    frames = base_observation[:, None, :].expand(
        batch_size, history_length, base_obs_dim
    )
    validity = torch.ones(
        batch_size,
        history_length,
        dtype=base_observation.dtype,
        device=base_observation.device,
    )
    return torch.cat([frames.reshape(batch_size, -1), validity], dim=1)


def make_structured_input(base_observation, action_dim, history_length):
    batch_size = base_observation.shape[0]
    augmented_dim = mobility_history_observation_dim(
        base_observation.shape[1], action_dim, history_length
    )
    augmented = torch.zeros(
        batch_size,
        augmented_dim,
        dtype=base_observation.dtype,
        device=base_observation.device,
    )
    augmented[:, : base_observation.shape[1]] = base_observation
    if history_length > 1:
        augmented[:, -(history_length - 1) :] = 1.0
    return augmented


def build_actor(method, args, device, base_observation):
    history_spec = make_observation_history_spec(
        args.base_obs_dim, args.history_length
    )
    history_input = make_history_input(base_observation, args.history_length)
    structured_input = make_structured_input(
        base_observation, args.action_dim, args.history_length
    )

    if method == "mlp_sac":
        actor = MLPActor(args.base_obs_dim, args.action_dim, hidden_size=256)
        example = base_observation
    elif method == "gru_sac":
        actor = GRUHistoryActor(
            history_spec,
            args.action_dim,
            gru_hidden_size=128,
            hidden_size=256,
        )
        example = history_input
    elif method == "transformer_sac":
        actor = TransformerSACActor(
            history_spec,
            args.action_dim,
            hidden_size=256,
            embedding_dim=64,
            num_heads=4,
            feedforward_dim=128,
            num_layers=1,
        )
        example = history_input
    elif method == "bipartite_gnn_sac":
        actor = BipartiteGNNActor(
            args.base_obs_dim,
            args.action_dim,
            hidden_size=128,
            embedding_dim=32,
            num_layers=2,
        )
        example = base_observation
    elif method == "sg_sac":
        actor = StructuredSACActor(
            base_obs_dim=args.base_obs_dim,
            action_dim=args.action_dim,
            hidden_size=256,
            history_len=args.history_length,
            embedding_dim=32,
            num_heads=4,
            feedforward_dim=64,
            representation_variant="full",
            use_auxiliary_loss=False,
        )
        example = structured_input
    else:
        raise ValueError("Unknown method: {}".format(method))

    model = DeterministicDecision(actor).to(device)
    model.eval()
    return model, example


def count_trainable_parameters(model):
    return int(
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    )


def inference_context():
    """Use inference_mode when available, with no_grad for older PyTorch."""

    if hasattr(torch, "inference_mode"):
        return torch.inference_mode()
    return torch.no_grad()


def _sequence_shape(tensor, batch_first):
    if tensor.ndim == 2:
        return 1, int(tensor.shape[0])
    if tensor.ndim != 3:
        raise ValueError("Expected a two- or three-dimensional sequence tensor")
    if batch_first:
        return int(tensor.shape[0]), int(tensor.shape[1])
    return int(tensor.shape[1]), int(tensor.shape[0])


def estimate_dominant_macs(model, example_input):
    """Count dominant MACs executed by Linear, GRU, and MHA modules.

    Pooling, normalization, activation, indexing, and elementwise operations
    are intentionally excluded.  The resulting value is an auditable estimate
    of the dominant learned operations rather than a hardware-specific FLOP
    count.
    """

    total = [0]
    handles = []
    mha_output_projections = {
        id(module.out_proj)
        for module in model.modules()
        if isinstance(module, nn.MultiheadAttention)
    }

    def linear_hook(module, inputs, output):
        if id(module) in mha_output_projections:
            return
        if not torch.is_tensor(output):
            return
        total[0] += int(output.numel()) * int(module.in_features)

    def gru_hook(module, inputs, output):
        sequence = inputs[0]
        if not torch.is_tensor(sequence) or sequence.ndim != 3:
            return
        if module.batch_first:
            batch_size, time_steps = sequence.shape[:2]
        else:
            time_steps, batch_size = sequence.shape[:2]
        directions = 2 if module.bidirectional else 1
        layer_input = int(module.input_size)
        hidden = int(module.hidden_size)
        macs = 0
        for _ in range(int(module.num_layers)):
            per_direction = 3 * (
                int(layer_input) * hidden + hidden * hidden
            )
            macs += int(batch_size) * int(time_steps) * directions * per_direction
            layer_input = hidden * directions
        total[0] += int(macs)

    def mha_hook(module, inputs, output):
        query, key, value = inputs[:3]
        batch_first = bool(getattr(module, "batch_first", False))
        batch_size, query_length = _sequence_shape(
            query, batch_first
        )
        key_batch, key_length = _sequence_shape(key, batch_first)
        value_batch, value_length = _sequence_shape(
            value, batch_first
        )
        if batch_size != key_batch or batch_size != value_batch:
            raise ValueError("Multi-head attention batch dimensions differ")
        embed = int(module.embed_dim)
        query_dim = int(query.shape[-1])
        key_dim = int(key.shape[-1])
        value_dim = int(value.shape[-1])
        projections = batch_size * (
            query_length * query_dim * embed
            + key_length * key_dim * embed
            + value_length * value_dim * embed
            + query_length * embed * embed
        )
        attention = 2 * batch_size * query_length * key_length * embed
        total[0] += int(projections + attention)

    for module in model.modules():
        if isinstance(module, nn.MultiheadAttention):
            handles.append(module.register_forward_hook(mha_hook))
        elif isinstance(module, nn.GRU):
            handles.append(module.register_forward_hook(gru_hook))
        elif isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear_hook))

    try:
        with inference_context():
            model(example_input)
    finally:
        for handle in handles:
            handle.remove()
    return int(total[0])


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_latency(model, example_input, device, warmup, repeats, samples):
    with inference_context():
        for _ in range(warmup):
            model(example_input)
    synchronize(device)

    samples = min(int(samples), int(repeats))
    calls_per_sample = max(1, int(math.ceil(float(repeats) / samples)))
    actual_repeats = samples * calls_per_sample
    timings_ms = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        events = []
        with inference_context():
            for _ in range(samples):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(calls_per_sample):
                    model(example_input)
                end.record()
                events.append((start, end))
        synchronize(device)
        timings_ms = [
            start.elapsed_time(end) / calls_per_sample for start, end in events
        ]
        peak_memory_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
    else:
        with inference_context():
            for _ in range(samples):
                start = time.perf_counter_ns()
                for _ in range(calls_per_sample):
                    model(example_input)
                elapsed = time.perf_counter_ns() - start
                timings_ms.append(elapsed / 1.0e6 / calls_per_sample)
        peak_memory_mb = None

    return {
        "latency_median_ms": float(np.median(timings_ms)),
        "latency_p95_ms": float(np.percentile(timings_ms, 95)),
        "latency_mean_ms": float(np.mean(timings_ms)),
        "latency_std_ms": float(np.std(timings_ms)),
        "peak_inference_memory_mb": peak_memory_mb,
        "timing_samples": int(samples),
        "measured_decisions": int(actual_repeats),
    }


def human_count(value):
    value = float(value)
    if value >= 1.0e9:
        return "{:.3f} G".format(value / 1.0e9)
    if value >= 1.0e6:
        return "{:.3f} M".format(value / 1.0e6)
    if value >= 1.0e3:
        return "{:.3f} K".format(value / 1.0e3)
    return str(int(value))


def markdown_table(results):
    lines = [
        "| Method | Actor Parameters | Estimated MACs / Decision | "
        "Median / P95 Latency (ms) | Peak Inference Memory (MB) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        peak = result["peak_inference_memory_mb"]
        peak_text = "N/A" if peak is None else "{:.2f}".format(peak)
        lines.append(
            "| {method} | {parameters} | {macs} | {median:.3f} / "
            "{p95:.3f} | {peak} |".format(
                method=result["method_label"],
                parameters=human_count(result["actor_parameters"]),
                macs=human_count(result["estimated_macs_per_decision"]),
                median=result["latency_median_ms"],
                p95=result["latency_p95_ms"],
                peak=peak_text,
            )
        )
    return "\n".join(lines)


def metadata(args, device):
    if device.type == "cuda":
        device_name = torch.cuda.get_device_name(device)
    else:
        device_name = platform.processor() or platform.machine()
    return {
        "device": str(device),
        "device_name": device_name,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "base_obs_dim": int(args.base_obs_dim),
        "action_dim": int(args.action_dim),
        "history_length": int(args.history_length),
        "warmup_decisions": int(args.warmup),
        "requested_measured_decisions": int(args.repeats),
        "latency_samples": int(args.latency_samples),
        "batch_size": 1,
        "mac_scope": (
            "dominant learned MACs from Linear, GRU, and Multi-head "
            "Attention operations; normalization, activation, pooling, "
            "indexing, and elementwise operations excluded"
        ),
        "memory_scope": (
            "CUDA peak allocated memory after warm-up, including the actor, "
            "input, output, and temporary inference tensors"
        ),
    }


def write_outputs(output_dir, run_metadata, results, table):
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "computational_efficiency.json"
    csv_path = output_dir / "computational_efficiency.csv"
    markdown_path = output_dir / "computational_efficiency_table.md"

    json_path.write_text(
        json.dumps(
            {"metadata": run_metadata, "results": results},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "method",
            "method_label",
            "actor_parameters",
            "estimated_macs_per_decision",
            "latency_median_ms",
            "latency_p95_ms",
            "latency_mean_ms",
            "latency_std_ms",
            "peak_inference_memory_mb",
            "timing_samples",
            "measured_decisions",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    markdown_path.write_text(table + "\n", encoding="utf-8")
    return json_path, csv_path, markdown_path


def main():
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)
    device = resolve_device(args.device)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    base_observation = torch.randn(
        1, args.base_obs_dim, dtype=torch.float32, device=device
    )
    results = []
    for method in METHOD_ORDER:
        if method not in args.methods:
            continue
        model, example_input = build_actor(
            method, args, device, base_observation
        )
        parameter_count = count_trainable_parameters(model)
        estimated_macs = estimate_dominant_macs(model, example_input)
        latency = benchmark_latency(
            model,
            example_input,
            device,
            warmup=args.warmup,
            repeats=args.repeats,
            samples=args.latency_samples,
        )
        result = {
            "method": method,
            "method_label": METHOD_LABELS[method],
            "actor_parameters": parameter_count,
            "estimated_macs_per_decision": estimated_macs,
        }
        result.update(latency)
        results.append(result)

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    run_metadata = metadata(args, device)
    table = markdown_table(results)
    print(table)
    if not args.stdout_only:
        paths = write_outputs(args.output_dir, run_metadata, results, table)
        print("\nWrote:")
        for path in paths:
            print("  {}".format(path))


if __name__ == "__main__":
    main()

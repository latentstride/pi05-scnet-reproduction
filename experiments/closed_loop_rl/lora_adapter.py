"""Action-Expert LoRA adapter (rank=8, B=0) + exact FP32 Merge-on-Export for serve_ema.py.

Freezes PaliGemma/img and gemma_2b (including existing llm_lora). Injects configurable
low-rank (A, B) deltas onto the 5 action_expert_gemma300m einsums plus unfreezes the 8
action_io_time_mlp leaves (~7.7M–8.3M trainable params depending on rank).

Export merges ΔW = (alpha / rank) * einsum(A, B) directly into original FP32 EMA2000 shards
so serve_ema.py and load_ema_partition.py load the resulting 52-shard safetensors checkpoint
with zero code changes and exact 0.0 numerical error when B == 0.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np

from experiments.transfer_events.common import FINAL, digest, read, require, save, sha

# Exact 5 action_expert_gemma300m einsum leaves from trainable-parameters.json.
# Each entry specifies: (full_shape, a_shape_fn, b_shape_fn, einsum_eq)
ACTION_EXPERT_LORA_SPECS = {
    "PaliGemma/llm/layers/attn/q_einsum_1/w": dict(
        shape=(18, 8, 1024, 256),
        einsum="lhir,lhrd->lhid",
    ),
    "PaliGemma/llm/layers/attn/kv_einsum_1/w": dict(
        shape=(18, 2, 1, 1024, 256),
        einsum="lkhor,lkhrd->lkhod",
    ),
    "PaliGemma/llm/layers/attn/attn_vec_einsum_1/w": dict(
        shape=(18, 8, 256, 1024),
        einsum="lhdr,lhro->lhdo",
    ),
    "PaliGemma/llm/layers/mlp_1/gating_einsum": dict(
        shape=(18, 2, 1024, 4096),
        einsum="lkir,lkro->lkio",
    ),
    "PaliGemma/llm/layers/mlp_1/linear": dict(
        shape=(18, 4096, 1024),
        einsum="lir,lro->lio",
    ),
}

ACTION_IO_TIME_MLP_PATHS = (
    "action_in_proj/bias",
    "action_in_proj/kernel",
    "action_out_proj/bias",
    "action_out_proj/kernel",
    "time_mlp_in/bias",
    "time_mlp_in/kernel",
    "time_mlp_out/bias",
    "time_mlp_out/kernel",
)

DEFAULT_LORA_RANK = 8
DEFAULT_LORA_ALPHA = 16.0
DEFAULT_LORA_INIT_STD = 0.01


def _atomic_save(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    save(tmp, obj)
    tmp.replace(path)


def lora_factor_shapes(weight_shape: tuple[int, ...], rank: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return (a_shape, b_shape) factoring the trailing two dims (..., d_in, d_out)."""
    require(len(weight_shape) >= 2, f"LoRA target must have >=2 dims, got {weight_shape}")
    require(type(rank) is int and rank > 0, "rank must be positive int")
    prefix = tuple(weight_shape[:-2])
    d_in, d_out = int(weight_shape[-2]), int(weight_shape[-1])
    return prefix + (d_in, rank), prefix + (rank, d_out)


def lora_delta(lora_a, lora_b, *, scale: float, einsum_eq: str, xp=np):
    """Compute low-rank weight delta `(alpha / rank) * einsum(A, B)` in NumPy or JAX."""
    return xp.asarray(scale, dtype=lora_a.dtype) * xp.einsum(einsum_eq, lora_a, lora_b)


def count_adapter_params(adapter: dict) -> dict:
    lora_n = sum(
        int(np.asarray(pair["a"]).size + np.asarray(pair["b"]).size)
        for pair in adapter["lora"].values()
    )
    io_n = sum(int(np.asarray(arr).size) for arr in adapter["action_io"].values())
    total = lora_n + io_n
    return dict(
        lora_params=lora_n,
        action_io_params=io_n,
        total_trainable_params=total,
        approx_fp32_mb=round(total * 4 / (1024 * 1024), 2),
    )


def init_lora_adapter(
    ema_weights: dict[str, np.ndarray],
    *,
    rank: int = DEFAULT_LORA_RANK,
    alpha: float = DEFAULT_LORA_ALPHA,
    init_std: float = DEFAULT_LORA_INIT_STD,
    seed: int = 42,
    lora_specs: dict[str, dict] | None = None,
    action_io_paths: tuple[str, ...] | None = None,
) -> dict:
    """Initialize B=0 LoRA factors on action_expert einsums + unfrozen action_io_time_mlp copy."""
    require(type(rank) is int and rank > 0, "rank must be positive int")
    require(math.isfinite(alpha) and alpha > 0.0, "alpha must be positive")
    specs = ACTION_EXPERT_LORA_SPECS if lora_specs is None else lora_specs
    io_paths = ACTION_IO_TIME_MLP_PATHS if action_io_paths is None else action_io_paths

    rng = np.random.default_rng(int(seed))
    lora = {}
    for path in sorted(specs):
        require(path in ema_weights, f"Missing LoRA target leaf in EMA weights: {path}")
        w = np.asarray(ema_weights[path])
        expected_shape = tuple(specs[path]["shape"])
        require(tuple(w.shape) == expected_shape, f"Shape mismatch for {path}: {w.shape} != {expected_shape}")
        a_shape, b_shape = lora_factor_shapes(expected_shape, rank)
        lora[path] = dict(
            a=rng.normal(0.0, init_std, size=a_shape).astype(np.float32),
            b=np.zeros(b_shape, dtype=np.float32),
        )

    action_io = {}
    for path in io_paths:
        require(path in ema_weights, f"Missing action_io leaf in EMA weights: {path}")
        action_io[path] = np.asarray(ema_weights[path], dtype=np.float32).copy()

    return dict(
        lora=lora,
        action_io=action_io,
        config=dict(
            rank=int(rank),
            alpha=float(alpha),
            scale=float(alpha) / float(rank),
            init_std=float(init_std),
            seed=int(seed),
            lora_targets={p: dict(shape=list(s["shape"]), einsum=s["einsum"]) for p, s in specs.items()},
            action_io_paths=list(io_paths),
        ),
    )


def apply_lora_to_flat_weights(
    frozen_weights: dict[str, object],
    adapter_params: dict,
    *,
    config: dict,
    xp=np,
) -> dict[str, object]:
    """Functionally overlay trainable LoRA deltas & action_io leaves onto frozen EMA weights.

    Pure functional (JAX-differentiable w.r.t. `adapter_params`; `frozen_weights` is never mutated,
    guaranteeing zero gradients on vision_img / gemma_2b / llm_lora / frozen action_expert base).
    """
    scale = float(config["alpha"]) / float(config["rank"])
    lora_targets = config["lora_targets"]
    out = dict(frozen_weights)

    for path, factors in adapter_params["lora"].items():
        base_w = out[path]
        eq = lora_targets[path]["einsum"]
        delta = lora_delta(factors["a"], factors["b"], scale=scale, einsum_eq=eq, xp=xp)
        out[path] = base_w + delta.astype(base_w.dtype)

    for path, arr in adapter_params["action_io"].items():
        base_w = out[path]
        out[path] = arr.astype(base_w.dtype)

    return out


def merge_lora_fp32(ema_fp32_weights: dict[str, np.ndarray], adapter: dict) -> dict[str, np.ndarray]:
    """Strictly merge LoRA deltas into original FP32 EMA2000 weights in FP32 precision.

    When all lora_b == 0 and action_io == initial EMA2000, every merged leaf is bit-for-bit
    identical (0.0 max absolute error) to `ema_fp32_weights`.
    """
    cfg = adapter["config"]
    scale = float(cfg["alpha"]) / float(cfg["rank"])
    lora_targets = cfg["lora_targets"]

    merged = {}
    for path, arr in ema_fp32_weights.items():
        w = np.asarray(arr, dtype=np.float32)
        if path in adapter["lora"]:
            a = np.asarray(adapter["lora"][path]["a"], dtype=np.float32)
            b = np.asarray(adapter["lora"][path]["b"], dtype=np.float32)
            eq = lora_targets[path]["einsum"]
            delta = (np.float32(scale) * np.einsum(eq, a, b, optimize=True)).astype(np.float32)
            require(delta.shape == w.shape, f"Delta shape mismatch on {path}")
            merged[path] = (w + delta).astype(np.float32)
        elif path in adapter["action_io"]:
            io_arr = np.asarray(adapter["action_io"][path], dtype=np.float32)
            require(io_arr.shape == w.shape, f"action_io shape mismatch on {path}")
            merged[path] = io_arr.copy()
        else:
            merged[path] = w.copy()
    return merged


def compute_adapter_delta_norms(ema_fp32_weights: dict[str, np.ndarray], adapter: dict) -> dict:
    """Compute exact FP32 L2 and max-abs parameter drift ΔW relative to initial EMA2000."""
    cfg = adapter["config"]
    scale = float(cfg["alpha"]) / float(cfg["rank"])
    lora_targets = cfg["lora_targets"]

    lora_sq = 0.0
    lora_max = 0.0
    for path, factors in adapter["lora"].items():
        a = np.asarray(factors["a"], dtype=np.float32)
        b = np.asarray(factors["b"], dtype=np.float32)
        eq = lora_targets[path]["einsum"]
        delta = (np.float32(scale) * np.einsum(eq, a, b, optimize=True)).astype(np.float32)
        lora_sq += float(np.sum(delta.astype(np.float64) ** 2))
        lora_max = max(lora_max, float(np.max(np.abs(delta))))

    io_sq = 0.0
    io_max = 0.0
    for path, arr in adapter["action_io"].items():
        diff = np.asarray(arr, dtype=np.float32) - np.asarray(ema_fp32_weights[path], dtype=np.float32)
        io_sq += float(np.sum(diff.astype(np.float64) ** 2))
        io_max = max(io_max, float(np.max(np.abs(diff))))

    return dict(
        lora_delta_l2=round(float(np.sqrt(lora_sq)), 6),
        lora_delta_max_abs=round(lora_max, 6),
        action_io_delta_l2=round(float(np.sqrt(io_sq)), 6),
        action_io_delta_max_abs=round(io_max, 6),
        total_delta_l2=round(float(np.sqrt(lora_sq + io_sq)), 6),
        total_delta_max_abs=round(max(lora_max, io_max), 6),
    )


def save_incremental_checkpoint(ckpt_dir: str | Path, adapter: dict, metadata: dict | None = None) -> Path:
    """Atomically save compact incremental adapter checkpoint (~31–33 MB fp32)."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for path, factors in adapter["lora"].items():
        arrays[f"lora::{path}::a"] = np.asarray(factors["a"], dtype=np.float32)
        arrays[f"lora::{path}::b"] = np.asarray(factors["b"], dtype=np.float32)
    for path, arr in adapter["action_io"].items():
        arrays[f"io::{path}"] = np.asarray(arr, dtype=np.float32)

    npz_path = ckpt_dir / "adapter_weights.npz"
    tmp_npz = ckpt_dir / "adapter_weights.tmp.npz"
    np.savez(tmp_npz, **arrays)
    tmp_npz.replace(npz_path)

    meta = dict(
        config=adapter["config"],
        param_counts=count_adapter_params(adapter),
        weights_sha256=sha(npz_path),
        metadata=dict(metadata or {}),
    )
    _atomic_save(ckpt_dir / "adapter_meta.json", meta)
    return ckpt_dir


def load_incremental_checkpoint(ckpt_dir: str | Path) -> tuple[dict, dict]:
    """Load and SHA-256 verify a saved incremental adapter checkpoint."""
    ckpt_dir = Path(ckpt_dir)
    meta = read(ckpt_dir / "adapter_meta.json")
    npz_path = ckpt_dir / "adapter_weights.npz"
    require(sha(npz_path) == meta["weights_sha256"], "adapter_weights.npz SHA-256 mismatch")

    lora = {}
    action_io = {}
    with np.load(npz_path) as data:
        for key in data.files:
            if key.startswith("lora::"):
                _, path, kind = key.split("::")
                lora.setdefault(path, {})[kind] = np.asarray(data[key], dtype=np.float32)
            elif key.startswith("io::"):
                path = key[len("io::") :]
                action_io[path] = np.asarray(data[key], dtype=np.float32)
    adapter = dict(lora=lora, action_io=action_io, config=meta["config"])
    return adapter, meta


def load_ema_safetensors_flat(ema_dir: str | Path, *, load_file_fn=None) -> tuple[dict[str, np.ndarray], dict]:
    """Load all indexed tensors from an EMA2000 safetensors directory into a flat FP32 dict."""
    ema_dir = Path(ema_dir).expanduser().resolve()
    index = read(ema_dir / "ema.safetensors.index.json")
    weight_map = index["weight_map"]
    if load_file_fn is None:
        from safetensors.numpy import load_file as load_file_fn

    flat = {}
    for shard_name in sorted(set(weight_map.values())):
        shard_path = (ema_dir / shard_name).resolve()
        require(shard_path.parent == ema_dir and shard_path.suffix == ".safetensors", f"bad shard {shard_name}")
        shard_tensors = load_file_fn(str(shard_path))
        for name, arr in shard_tensors.items():
            require(weight_map.get(name) == shard_name, f"unindexed tensor {name} in {shard_name}")
            flat[name] = np.asarray(arr, dtype=np.float32)
    require(set(flat) == set(weight_map), "missing indexed tensors when loading EMA safetensors")
    return flat, index


def export_merged_ema_safetensors(
    ema2000_dir: str | Path,
    adapter: dict,
    output_dir: str | Path,
    *,
    metadata: dict | None = None,
    load_file_fn=None,
    save_file_fn=None,
) -> dict:
    """Merge adapter into original FP32 EMA2000 shards and export serve_ema.py-compatible 52 shards."""
    ema2000_dir = Path(ema2000_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if save_file_fn is None:
        from safetensors.numpy import save_file as save_file_fn

    orig_flat, index = load_ema_safetensors_flat(ema2000_dir, load_file_fn=load_file_fn)
    merged_flat = merge_lora_fp32(orig_flat, adapter)
    weight_map = index["weight_map"]

    by_shard: dict[str, dict[str, np.ndarray]] = {}
    for name, shard_name in weight_map.items():
        by_shard.setdefault(shard_name, {})[name] = merged_flat[name]

    shard_hashes = {}
    for shard_name in sorted(by_shard):
        dest = output_dir / shard_name
        tmp = output_dir / (shard_name + ".tmp")
        save_file_fn(by_shard[shard_name], str(tmp))
        tmp.replace(dest)
        shard_hashes[shard_name] = sha(dest)

    _atomic_save(output_dir / "ema.safetensors.index.json", index)

    norm_src = ema2000_dir / "norm_stats.json"
    if not norm_src.is_file():
        norm_src = FINAL / "norm_stats.json"
    norm_dest = output_dir / "norm_stats.json"
    shutil.copyfile(norm_src, norm_dest)

    max_delta_by_leaf = {}
    for name in sorted(orig_flat):
        diff = float(np.max(np.abs(merged_flat[name] - orig_flat[name])))
        if diff > 0.0:
            max_delta_by_leaf[name] = diff

    manifest = dict(
        stage="M3_MERGED_EMA_EXPORT",
        source_ema2000_dir=str(ema2000_dir),
        output_dir=str(output_dir),
        num_shards=len(shard_hashes),
        num_leaves=len(merged_flat),
        modified_leaves=len(max_delta_by_leaf),
        max_abs_delta_overall=max(max_delta_by_leaf.values(), default=0.0),
        max_delta_by_leaf=max_delta_by_leaf,
        norm_stats_sha256=sha(norm_dest),
        index_sha256=sha(output_dir / "ema.safetensors.index.json"),
        adapter_config=adapter["config"],
        param_counts=count_adapter_params(adapter),
        metadata=dict(metadata or {}),
        shard_sha256=shard_hashes,
    )
    manifest["export_sha256"] = digest(manifest)
    _atomic_save(output_dir / "m3_export_manifest.json", manifest)
    return manifest

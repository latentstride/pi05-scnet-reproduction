"""M3-A (RFT-LoRA) and M3-B (Key-Window Flow-DPO-LoRA) JAX/Flax training & FP32 merge-export."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from experiments.closed_loop_rl.datasets import (
    PROMPT,
    Clean150TrainReader,
    build_dpo_window_pairs,
    build_rft_positive_pool,
    load_norm_stats,
    load_query_npz,
    perturb_state_samples,
)
from experiments.closed_loop_rl.hard_seeds import DEFAULT_OUTPUT as DEFAULT_SUBSET
from experiments.closed_loop_rl.hard_seeds import verify_hard_subset
from experiments.closed_loop_rl.lora_adapter import (
    DEFAULT_LORA_ALPHA,
    DEFAULT_LORA_RANK,
    apply_lora_to_flat_weights,
    compute_adapter_delta_norms,
    count_adapter_params,
    export_merged_ema_safetensors,
    init_lora_adapter,
    load_ema_safetensors_flat,
    save_incremental_checkpoint,
)
from experiments.transfer_events.common import ROOT, read, require, save
from experiments.transfer_events.plan import SEEDS

# OpenPI pi0.py compute_loss returns `jnp.mean(jnp.square(v_t - u_t), axis=-1)` over all
# 32 padded model action dimensions (14 active ARX-X5 dims + 18 zero-padded dims).
# Using native 32-dim mean (`active_dim_scale = 1.0`), EMA2000 step-2000 flow_loss ~= 0.00405,
# so beta = 150.0 places DPO logits `beta * implicit_margin` right in the healthy [0.3, 1.5] band.
OPENPI_ACTION_DIM = 32
ARX_ACTIVE_DIM = 14
ACTIVE_DIM_RESCALE = OPENPI_ACTION_DIM / ARX_ACTIVE_DIM


def _atomic_save(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    save(tmp, obj)
    tmp.replace(path)


def verify_no_val_or_holdout_leakage(seeds, *, subset_path: str | Path = DEFAULT_SUBSET) -> bool:
    """Fail-closed training leakage guard: strictly reject any RL_VAL or H seed."""
    verify_hard_subset(subset_path)
    subset = read(subset_path)
    allowed_train = set(subset["splits"]["RL_TRAIN"])
    val_seeds = set(subset["splits"]["RL_VAL"])
    holdout_seeds = set(SEEDS["H"])
    seed_set = {int(s) for s in seeds}
    require(not seed_set.intersection(val_seeds), f"M3 leakage guard: RL_VAL seeds forbidden: {sorted(seed_set & val_seeds)}")
    require(not seed_set.intersection(holdout_seeds), f"M3 leakage guard: H seeds forbidden: {sorted(seed_set & holdout_seeds)}")
    require(seed_set.issubset(allowed_train), f"M3 leakage guard: non-RL_TRAIN seeds found: {sorted(seed_set - allowed_train)}")
    return True


def warmup_cosine_lr(
    step: int,
    *,
    peak_lr: float = 1e-5,
    end_lr: float = 1e-6,
    warmup_steps: int = 20,
    total_steps: int = 250,
) -> float:
    """Linear warmup followed by cosine decay; 1-indexed optimizer step."""
    require(step >= 1, "step must be >= 1")
    require(total_steps >= warmup_steps >= 0, "bad warmup/total steps")
    if warmup_steps > 0 and step <= warmup_steps:
        return float(peak_lr * (step / warmup_steps))
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / denom))
    return float(end_lr + 0.5 * (peak_lr - end_lr) * (1.0 + math.cos(math.pi * progress)))


def _softplus(x, xp):
    return xp.logaddexp(xp.zeros_like(x), x)


def flow_dpo_loss(
    loss_pi_w,
    loss_pi_l,
    loss_ref_w,
    loss_ref_l,
    *,
    beta: float = 150.0,
    active_dim_scale: float = 1.0,
    xp=np,
):
    """Compute Flow-DPO preference loss from per-sample flow-matching MSE scalars.

    For each `(chosen, rejected)` pair evaluated under the SAME `(time, noise)` key:
      diff_w = (loss_pi_w - loss_ref_w) * active_dim_scale
      diff_l = (loss_pi_l - loss_ref_l) * active_dim_scale
      implicit_margin = -(diff_w - diff_l)   # positive when policy improves chosen over rejected vs ref
      logits = beta * implicit_margin
      loss_dpo = mean(softplus(-logits))     # == -mean(log sigmoid(beta * implicit_margin))
    """
    scale = xp.asarray(active_dim_scale, dtype=loss_pi_w.dtype)
    diff_w = (loss_pi_w - loss_ref_w) * scale
    diff_l = (loss_pi_l - loss_ref_l) * scale
    implicit_margin = -(diff_w - diff_l)
    logits = xp.asarray(beta, dtype=loss_pi_w.dtype) * implicit_margin
    loss = xp.mean(_softplus(-logits, xp))
    dpo_acc = xp.mean((implicit_margin > 0).astype(loss_pi_w.dtype))
    return loss, dict(
        dpo_acc=dpo_acc,
        implicit_margin=implicit_margin,
        scaled_logit=logits,
        diff_w=diff_w,
        diff_l=diff_l,
    )


def _unflatten_slash_dict(flat_dict: dict[str, object]) -> dict:
    tree: dict = {}
    for slash_key, val in flat_dict.items():
        cursor = tree
        parts = slash_key.split("/")
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = val
    return tree


def _build_state_leaf_mapping(jax, params_template, expected_keys):
    """Map exact JAX PyTree leaf order of `params_template` (nnx.State) to slash-separated keys."""
    from flax.traverse_util import flatten_dict

    leaves, treedef = jax.tree_util.tree_flatten(params_template)
    id_state = jax.tree_util.tree_unflatten(treedef, list(range(len(leaves))))
    flat_ids = flatten_dict(id_state.to_pure_dict())
    idx_to_key = {"/".join(str(p) for p in path_tuple): int(leaf_idx) for path_tuple, leaf_idx in flat_ids.items()}
    rev = {idx: key for key, idx in idx_to_key.items()}
    require(len(rev) == len(leaves), f"State leaf count mismatch: {len(rev)} vs {len(leaves)}")
    leaf_keys = tuple(rev[i] for i in range(len(leaves)))
    require(set(leaf_keys) == set(expected_keys), "EMA safetensors keys do not match params_template leaves")
    return treedef, leaf_keys


def _device_vram_gb(jax) -> dict:
    try:
        stats = jax.local_devices()[0].memory_stats()
        if stats:
            return dict(
                vram_in_use_gb=round(float(stats.get("bytes_in_use", 0)) / 1e9, 3),
                peak_vram_gb=round(float(stats.get("peak_bytes_in_use", 0)) / 1e9, 3),
            )
    except Exception:
        pass
    return dict(vram_in_use_gb=None, peak_vram_gb=None)


def _prepare_jax_model_and_adapter(
    *,
    project_root: Path,
    runtime_root: Path,
    base_params: Path,
    ema2000_dir: Path,
    rank: int,
    alpha: float,
    seed: int,
):
    """Load frozen PACE base + EMA2000 into bf16 frozen tree, plus fp32 trainable LoRA/IO adapter."""
    native_dir = project_root / "experiments/final_clean150_ema"
    if str(native_dir) not in sys.path:
        sys.path.insert(0, str(native_dir))
    from runtime_paths import configure_imports

    configure_imports(str(runtime_root))
    import ema_model as model
    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp
    try:
        from scripts.step5_arx.data import PROMPT as runtime_prompt
    except Exception:
        runtime_prompt = PROMPT

    norm_stats = load_norm_stats(ema2000_dir / "norm_stats.json")
    graph, params_template, frozen_base, _, _, _ = model.load(
        project_root, with_optimizer=False, base_params=str(base_params)
    )
    ema_fp32_flat, _ = load_ema_safetensors_flat(ema2000_dir)
    params_treedef, params_leaf_keys = _build_state_leaf_mapping(jax, params_template, ema_fp32_flat.keys())
    adapter_np = init_lora_adapter(ema_fp32_flat, rank=rank, alpha=alpha, seed=seed)

    # Keep all 52 EMA2000 leaves in bf16 on device as the immutable reference/base state
    # (saves VRAM and ensures frozen initial action_io_time_mlp snapshot is permanently preserved).
    frozen_ema_bf16 = {k: jax.device_put(jnp.asarray(v, dtype=jnp.bfloat16)) for k, v in ema_fp32_flat.items()}
    trainable_jax = dict(
        lora={
            p: dict(
                a=jax.device_put(jnp.asarray(ab["a"], dtype=jnp.float32)),
                b=jax.device_put(jnp.asarray(ab["b"], dtype=jnp.float32)),
            )
            for p, ab in adapter_np["lora"].items()
        },
        action_io={
            p: jax.device_put(jnp.asarray(arr, dtype=jnp.float32))
            for p, arr in adapter_np["action_io"].items()
        },
    )
    policy = model.NativePolicy(norm_stats)
    return dict(
        graph=graph,
        params_template=params_template,
        params_treedef=params_treedef,
        params_leaf_keys=params_leaf_keys,
        ema_fp32_flat=ema_fp32_flat,
        frozen_base=frozen_base,
        frozen_ema_bf16=frozen_ema_bf16,
        trainable_jax=trainable_jax,
        adapter_config=adapter_np["config"],
        param_counts=count_adapter_params(adapter_np),
        policy=policy,
        norm_stats=norm_stats,
        runtime_prompt=str(runtime_prompt),
        nnx=nnx,
    )


def _adapter_jax_to_numpy(trainable_jax: dict, adapter_config: dict) -> dict:
    return dict(
        lora={
            p: dict(a=np.asarray(ab["a"], dtype=np.float32), b=np.asarray(ab["b"], dtype=np.float32))
            for p, ab in trainable_jax["lora"].items()
        },
        action_io={p: np.asarray(arr, dtype=np.float32) for p, arr in trainable_jax["action_io"].items()},
        config=adapter_config,
    )


def _merge_ema_state(jax, params_treedef, params_leaf_keys, flat_weights: dict):
    """Reconstruct an `nnx.State` preserving exact VariableState PyTree structure (JAX-traceable)."""
    return jax.tree_util.tree_unflatten(params_treedef, [flat_weights[k] for k in params_leaf_keys])


def run_rft_training(
    *,
    output_dir: str | Path,
    project_root: str | Path,
    runtime_root: str | Path,
    base_params: str | Path,
    ema2000_dir: str | Path,
    clean150_h5: str | Path,
    m2_root: str | Path,
    m1_root: str | Path,
    subset_path: str | Path = DEFAULT_SUBSET,
    rank: int = DEFAULT_LORA_RANK,
    alpha: float = DEFAULT_LORA_ALPHA,
    total_steps: int = 250,
    warmup_steps: int = 20,
    peak_lr: float = 1e-5,
    end_lr: float = 1e-6,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    micro_batch: int = 4,
    grad_accum: int = 4,
    replay_ratio: float = 0.5,
    state_noise_rad: float = 0.003,
    checkpoint_steps: tuple[int, ...] = (150, 250),
    log_every: int = 10,
    seed: int = 42,
    max_minutes: float | None = None,
    max_cu: float | None = None,
    cu_rate_per_hr: float = 13.1,
    on_checkpoint=None,
) -> dict:
    """Execute M3-A (RFT-LoRA) training with 50% clean150 replay + 50% RL_TRAIN positive pool."""
    import jax
    import jax.numpy as jnp
    import optax

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    require(micro_batch >= 2 and micro_batch % 2 == 0, "micro_batch must be even >= 2 for 50/50 mix")

    t_model_start = time.monotonic()
    ctx = _prepare_jax_model_and_adapter(
        project_root=Path(project_root),
        runtime_root=Path(runtime_root),
        base_params=Path(base_params),
        ema2000_dir=Path(ema2000_dir),
        rank=rank,
        alpha=alpha,
        seed=seed,
    )
    model_load_s = round(time.monotonic() - t_model_start, 2)
    runtime_prompt = ctx["runtime_prompt"]
    print(
        f"[M3A MODEL READY] trainable={ctx['param_counts']['total_trainable_params']} "
        f"(lora={ctx['param_counts']['lora_params']}, action_io={ctx['param_counts']['action_io_params']}) | "
        f"load_s={model_load_s} | prompt={runtime_prompt!r}",
        flush=True,
    )

    t_pool_start = time.monotonic()
    pool_manifest = build_rft_positive_pool(
        m2_root=m2_root,
        m1_root=m1_root,
        subset_path=subset_path,
        output_manifest=out_dir / "rft_pool_manifest.json",
    )
    verify_no_val_or_holdout_leakage([e["seed"] for e in pool_manifest["episodes"]], subset_path=subset_path)
    pos_queries = pool_manifest["queries"]
    require(len(pos_queries) > 0, "empty RFT positive pool")

    # Preload 247 positive query npz samples into host RAM (~115 MB total -> eliminates Drive I/O bottleneck).
    pos_cache = [load_query_npz(q["npz_path"], prompt=runtime_prompt) for q in pos_queries]
    pool_preload_s = round(time.monotonic() - t_pool_start, 2)
    print(
        f"[M3A POOL READY] eps={pool_manifest['total_episodes']} queries={pool_manifest['total_queries']} "
        f"(m2={pool_manifest['m2_queries']}, m1={pool_manifest['m1_queries']}) | preload_s={pool_preload_s}",
        flush=True,
    )

    graph = ctx["graph"]
    params_treedef = ctx["params_treedef"]
    params_leaf_keys = ctx["params_leaf_keys"]
    ema_fp32_flat = ctx["ema_fp32_flat"]
    frozen_base = ctx["frozen_base"]
    frozen_ema_bf16 = ctx["frozen_ema_bf16"]
    trainable = ctx["trainable_jax"]
    adapter_cfg = ctx["adapter_config"]
    policy = ctx["policy"]
    nnx = ctx["nnx"]

    n_replay = max(1, int(round(micro_batch * replay_ratio)))
    n_pos = micro_batch - n_replay
    require(n_pos >= 1, "at least 1 positive sample per microbatch required")

    tx = optax.chain(optax.clip_by_global_norm(grad_clip), optax.adamw(1.0, weight_decay=weight_decay))
    opt_state = tx.init(trainable)

    @jax.jit
    def grad_step(adp, f_ema, f_base, key, obs, target):
        def loss_fn(a):
            merged_flat = apply_lora_to_flat_weights(f_ema, a, config=adapter_cfg, xp=jnp)
            ema_state = _merge_ema_state(jax, params_treedef, params_leaf_keys, merged_flat)
            pi = nnx.merge(graph, ema_state, f_base)
            pi.train()
            per_sample = jnp.mean(pi.compute_loss(key, obs, target, train=True), axis=-1)
            total_l = jnp.mean(per_sample)
            rep_l = jnp.mean(per_sample[:n_replay])
            pos_l = jnp.mean(per_sample[n_replay:])
            return total_l, (rep_l, pos_l)

        return jax.value_and_grad(loss_fn, has_aux=True)(adp)

    @jax.jit
    def accum_add(a, b):
        return jax.tree.map(lambda x, y: x + y, a, b)

    @jax.jit
    def apply_update(adp, o_state, grad_sum, lr_val):
        g = jax.tree.map(lambda x: x / float(grad_accum), grad_sum)
        updates, o_state = tx.update(g, o_state, adp)
        scaled = jax.tree.map(lambda u: lr_val * u, updates)
        adp = optax.apply_updates(adp, scaled)
        return adp, o_state, jnp.array([optax.global_norm(g), optax.global_norm(scaled)])

    rng = np.random.default_rng(int(seed))
    t0 = time.monotonic()
    jit_step1_s = None
    log_path = out_dir / "train_log.jsonl"
    saved_ckpts = []
    checkpoint_delta_norms = {}
    stop_reason = "completed"
    last_record = None

    with Clean150TrainReader(clean150_h5, subset_path=subset_path) as replay_ds:
        require(
            replay_ds.prompt == runtime_prompt,
            f"clean150 H5 prompt mismatch: {replay_ds.prompt!r} != {runtime_prompt!r}",
        )
        print(
            f"[CLEAN150 VERIFIED] episodes={replay_ds.num_episodes} windows={replay_ds.num_windows} "
            f"leakage_check=PASS",
            flush=True,
        )
        for step in range(1, total_steps + 1):
            grad_sum = None
            micro_losses, micro_rep, micro_pos = [], [], []
            for micro in range(grad_accum):
                idx = (step - 1) * grad_accum + micro + 1
                replay_samples = replay_ds.sample_batch(rng, n_replay)
                pos_idxs = rng.integers(0, len(pos_cache), size=n_pos)
                pos_samples = [pos_cache[int(i)] for i in pos_idxs]
                batch_samples = perturb_state_samples(
                    replay_samples + pos_samples, idx, sigma_rad=state_noise_rad
                )
                obs, target = policy.batch(batch_samples)
                key = jax.random.fold_in(jax.random.key(seed), idx)
                (loss_val, (rep_val, pos_val)), g = grad_step(
                    trainable, frozen_ema_bf16, frozen_base, key, obs, target
                )
                grad_sum = g if grad_sum is None else accum_add(grad_sum, g)
                micro_losses.append(float(loss_val))
                micro_rep.append(float(rep_val))
                micro_pos.append(float(pos_val))

            lr_val = warmup_cosine_lr(
                step,
                peak_lr=peak_lr,
                end_lr=end_lr,
                warmup_steps=warmup_steps,
                total_steps=total_steps,
            )
            trainable, opt_state, norms = apply_update(trainable, opt_state, grad_sum, jnp.asarray(lr_val, jnp.float32))
            norms_np = np.asarray(norms)
            if not np.isfinite(micro_losses).all() or not np.isfinite(norms_np).all():
                raise FloatingPointError(f"Non-finite M3-A update at step {step}")

            elapsed_s = time.monotonic() - t0
            if step == 1:
                jit_step1_s = round(elapsed_s, 2)
            est_cu = (elapsed_s / 3600.0) * cu_rate_per_hr
            vram = _device_vram_gb(jax)
            record = dict(
                mode="M3A_RFT_LORA",
                step=step,
                total_loss=round(float(np.mean(micro_losses)), 6),
                flow_loss=round(float(np.mean(micro_losses)), 6),
                replay_loss=round(float(np.mean(micro_rep)), 6),
                rl_pos_loss=round(float(np.mean(micro_pos)), 6),
                grad_norm=round(float(norms_np[0]), 6),
                update_norm=round(float(norms_np[1]), 6),
                learning_rate=lr_val,
                vram_in_use_gb=vram["vram_in_use_gb"],
                peak_vram_gb=vram["peak_vram_gb"],
                elapsed_s=round(elapsed_s, 2),
                est_cu=round(est_cu, 4),
            )
            last_record = record
            with log_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            if step == 1 or step % log_every == 0 or step == total_steps:
                print(json.dumps(record), flush=True)

            if step in checkpoint_steps:
                adp_np = _adapter_jax_to_numpy(trainable, adapter_cfg)
                d_norms = compute_adapter_delta_norms(ema_fp32_flat, adp_np)
                checkpoint_delta_norms[f"step-{step:04d}"] = d_norms
                ckpt_meta = dict(record, delta_norms=d_norms)
                ckpt_path = save_incremental_checkpoint(
                    out_dir / f"checkpoints/step-{step:04d}",
                    adp_np,
                    metadata=ckpt_meta,
                )
                saved_ckpts.append(str(ckpt_path))
                print(f"[CKPT DELTA_W step-{step:04d}] {json.dumps(d_norms)}", flush=True)
                if on_checkpoint is not None:
                    on_checkpoint(step, ckpt_path, ckpt_meta)

            if (max_minutes is not None and elapsed_s / 60.0 >= max_minutes) or (
                max_cu is not None and est_cu >= max_cu
            ):
                stop_reason = "budget_or_time_cap"
                if step not in checkpoint_steps:
                    adp_np = _adapter_jax_to_numpy(trainable, adapter_cfg)
                    d_norms = compute_adapter_delta_norms(ema_fp32_flat, adp_np)
                    checkpoint_delta_norms[f"step-{step:04d}"] = d_norms
                    ckpt_path = save_incremental_checkpoint(
                        out_dir / f"checkpoints/step-{step:04d}",
                        adp_np,
                        metadata=dict(record, delta_norms=d_norms),
                    )
                    saved_ckpts.append(str(ckpt_path))
                break

    train_total_s = round(time.monotonic() - t0, 2)
    t_export_start = time.monotonic()
    final_adapter = _adapter_jax_to_numpy(trainable, adapter_cfg)
    export_manifest = export_merged_ema_safetensors(
        ema2000_dir,
        final_adapter,
        out_dir / "merged_ema_safetensors",
        metadata=dict(
            mode="M3A_RFT_LORA",
            final_step=last_record["step"],
            stop_reason=stop_reason,
            delta_norms=compute_adapter_delta_norms(ema_fp32_flat, final_adapter),
        ),
    )
    export_s = round(time.monotonic() - t_export_start, 2)
    summary = dict(
        stage="M3A_RFT_LORA",
        stop_reason=stop_reason,
        final_record=last_record,
        param_counts=ctx["param_counts"],
        pool_queries=pool_manifest["total_queries"],
        pool_manifest_sha256=pool_manifest["manifest_sha256"],
        saved_checkpoints=saved_ckpts,
        checkpoint_delta_norms=checkpoint_delta_norms,
        timings_s=dict(
            model_load_s=model_load_s,
            pool_preload_s=pool_preload_s,
            jit_step1_s=jit_step1_s,
            train_steps_2_to_end_s=round(train_total_s - (jit_step1_s or 0.0), 2),
            train_total_s=train_total_s,
            fp32_merge_export_s=export_s,
        ),
        export_dir=str(out_dir / "merged_ema_safetensors"),
        export_sha256=export_manifest["export_sha256"],
        modified_leaves=export_manifest["modified_leaves"],
        max_abs_delta_overall=export_manifest["max_abs_delta_overall"],
    )
    _atomic_save(out_dir / "m3a_summary.json", summary)
    return summary


def run_dpo_training(
    *,
    output_dir: str | Path,
    project_root: str | Path,
    runtime_root: str | Path,
    base_params: str | Path,
    ema2000_dir: str | Path,
    clean150_h5: str | Path,
    m2_root: str | Path,
    m1_root: str | Path,
    subset_path: str | Path = DEFAULT_SUBSET,
    rank: int = DEFAULT_LORA_RANK,
    alpha: float = DEFAULT_LORA_ALPHA,
    beta: float = 150.0,
    lambda_sft: float = 1.0,
    active_dim_scale: float = 1.0,
    total_steps: int = 200,
    warmup_steps: int = 20,
    peak_lr: float = 1e-5,
    end_lr: float = 1e-6,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    micro_pairs: int = 2,
    micro_replay: int = 2,
    grad_accum: int = 4,
    state_noise_rad: float = 0.003,
    checkpoint_steps: tuple[int, ...] = (120, 200),
    log_every: int = 10,
    seed: int = 42,
    max_minutes: float | None = None,
    max_cu: float | None = None,
    cu_rate_per_hr: float = 13.1,
    on_checkpoint=None,
) -> dict:
    """Execute M3-B (Key-Window Flow-DPO-LoRA) starting fresh from EMA2000 with zero-copy pi_ref."""
    import jax
    import jax.numpy as jnp
    import optax

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_model_start = time.monotonic()
    ctx = _prepare_jax_model_and_adapter(
        project_root=Path(project_root),
        runtime_root=Path(runtime_root),
        base_params=Path(base_params),
        ema2000_dir=Path(ema2000_dir),
        rank=rank,
        alpha=alpha,
        seed=seed,
    )
    model_load_s = round(time.monotonic() - t_model_start, 2)
    runtime_prompt = ctx["runtime_prompt"]
    print(
        f"[M3B MODEL READY] trainable={ctx['param_counts']['total_trainable_params']} "
        f"(lora={ctx['param_counts']['lora_params']}, action_io={ctx['param_counts']['action_io_params']}) | "
        f"load_s={model_load_s} | prompt={runtime_prompt!r}",
        flush=True,
    )

    t_pool_start = time.monotonic()
    dpo_manifest = build_dpo_window_pairs(
        m2_root=m2_root,
        m1_root=m1_root,
        subset_path=subset_path,
        output_manifest=out_dir / "dpo_window_manifest.json",
    )
    verify_no_val_or_holdout_leakage([p["seed"] for p in dpo_manifest["episode_pairs"]], subset_path=subset_path)
    q_pairs = dpo_manifest["query_pairs"]
    require(len(q_pairs) > 0, "empty DPO aligned query pairs")

    # Preload unique npz files referenced by aligned key-window pairs into host RAM.
    unique_paths = sorted({p["chosen_npz"] for p in q_pairs} | {p["rejected_npz"] for p in q_pairs})
    npz_cache = {path: load_query_npz(path, prompt=runtime_prompt) for path in unique_paths}
    pool_preload_s = round(time.monotonic() - t_pool_start, 2)

    graph = ctx["graph"]
    params_treedef = ctx["params_treedef"]
    params_leaf_keys = ctx["params_leaf_keys"]
    ema_fp32_flat = ctx["ema_fp32_flat"]
    frozen_base = ctx["frozen_base"]
    # Immutable reference snapshot: includes frozen initial action_io_time_mlp and zero LoRA delta.
    frozen_ema_bf16 = ctx["frozen_ema_bf16"]
    trainable = ctx["trainable_jax"]
    adapter_cfg = ctx["adapter_config"]
    policy = ctx["policy"]
    nnx = ctx["nnx"]

    ref_ema_state = _merge_ema_state(jax, params_treedef, params_leaf_keys, frozen_ema_bf16)

    tx = optax.chain(optax.clip_by_global_norm(grad_clip), optax.adamw(1.0, weight_decay=weight_decay))
    opt_state = tx.init(trainable)

    @jax.jit
    def grad_step(adp, f_ema, f_ref_state, f_base, key_dpo, key_sft, obs_w, tgt_w, obs_l, tgt_l, obs_r, tgt_r):
        # Zero-copy immutable reference forward under shared `(time, noise)` key_dpo & train=False.
        pi_ref = nnx.merge(graph, f_ref_state, f_base)
        pi_ref.eval()
        ref_w = jax.lax.stop_gradient(jnp.mean(pi_ref.compute_loss(key_dpo, obs_w, tgt_w, train=False), axis=-1))
        ref_l = jax.lax.stop_gradient(jnp.mean(pi_ref.compute_loss(key_dpo, obs_l, tgt_l, train=False), axis=-1))

        def loss_fn(a):
            merged_flat = apply_lora_to_flat_weights(f_ema, a, config=adapter_cfg, xp=jnp)
            ema_state = _merge_ema_state(jax, params_treedef, params_leaf_keys, merged_flat)
            pi = nnx.merge(graph, ema_state, f_base)
            # DPO comparison uses train=False + identical key_dpo so step-0 diff == 0.0 identically.
            pi.eval()
            pi_w = jnp.mean(pi.compute_loss(key_dpo, obs_w, tgt_w, train=False), axis=-1)
            pi_l = jnp.mean(pi.compute_loss(key_dpo, obs_l, tgt_l, train=False), axis=-1)
            l_dpo, aux = flow_dpo_loss(
                pi_w,
                pi_l,
                ref_w,
                ref_l,
                beta=beta,
                active_dim_scale=active_dim_scale,
                xp=jnp,
            )
            pi.train()
            l_sft = jnp.mean(pi.compute_loss(key_sft, obs_r, tgt_r, train=True))
            total = l_dpo + jnp.asarray(lambda_sft, dtype=l_dpo.dtype) * l_sft
            return total, (l_dpo, l_sft, aux["dpo_acc"], aux["implicit_margin"], aux["scaled_logit"])

        return jax.value_and_grad(loss_fn, has_aux=True)(adp)

    @jax.jit
    def accum_add(a, b):
        return jax.tree.map(lambda x, y: x + y, a, b)

    @jax.jit
    def apply_update(adp, o_state, grad_sum, lr_val):
        g = jax.tree.map(lambda x: x / float(grad_accum), grad_sum)
        updates, o_state = tx.update(g, o_state, adp)
        scaled = jax.tree.map(lambda u: lr_val * u, updates)
        adp = optax.apply_updates(adp, scaled)
        return adp, o_state, jnp.array([optax.global_norm(g), optax.global_norm(scaled)])

    rng = np.random.default_rng(int(seed))
    t0 = time.monotonic()
    jit_step1_s = None
    log_path = out_dir / "train_log.jsonl"
    saved_ckpts = []
    checkpoint_delta_norms = {}
    stop_reason = "completed"
    last_record = None

    with Clean150TrainReader(clean150_h5, subset_path=subset_path) as replay_ds:
        require(
            replay_ds.prompt == runtime_prompt,
            f"clean150 H5 prompt mismatch: {replay_ds.prompt!r} != {runtime_prompt!r}",
        )
        for step in range(1, total_steps + 1):
            grad_sum = None
            totals, dpos, sfts, accs, margins, logits = [], [], [], [], [], []
            for micro in range(grad_accum):
                idx = (step - 1) * grad_accum + micro + 1
                pair_idxs = rng.integers(0, len(q_pairs), size=micro_pairs)
                chosen_batch = [npz_cache[q_pairs[int(i)]["chosen_npz"]] for i in pair_idxs]
                rejected_batch = [npz_cache[q_pairs[int(i)]["rejected_npz"]] for i in pair_idxs]
                replay_batch = perturb_state_samples(
                    replay_ds.sample_batch(rng, micro_replay), idx, sigma_rad=state_noise_rad
                )

                obs_w, tgt_w = policy.batch(chosen_batch)
                obs_l, tgt_l = policy.batch(rejected_batch)
                obs_r, tgt_r = policy.batch(replay_batch)

                key_dpo = jax.random.fold_in(jax.random.key(seed + 1000), idx)
                key_sft = jax.random.fold_in(jax.random.key(seed + 2000), idx)
                (tot_val, aux_vals), g = grad_step(
                    trainable,
                    frozen_ema_bf16,
                    ref_ema_state,
                    frozen_base,
                    key_dpo,
                    key_sft,
                    obs_w,
                    tgt_w,
                    obs_l,
                    tgt_l,
                    obs_r,
                    tgt_r,
                )
                grad_sum = g if grad_sum is None else accum_add(grad_sum, g)
                l_dpo, l_sft, dpo_acc, im_vec, lg_vec = aux_vals
                totals.append(float(tot_val))
                dpos.append(float(l_dpo))
                sfts.append(float(l_sft))
                accs.append(float(dpo_acc))
                margins.extend(np.asarray(im_vec).ravel().tolist())
                logits.extend(np.asarray(lg_vec).ravel().tolist())

            lr_val = warmup_cosine_lr(
                step,
                peak_lr=peak_lr,
                end_lr=end_lr,
                warmup_steps=warmup_steps,
                total_steps=total_steps,
            )
            trainable, opt_state, norms = apply_update(trainable, opt_state, grad_sum, jnp.asarray(lr_val, jnp.float32))
            norms_np = np.asarray(norms)
            if not np.isfinite(totals).all() or not np.isfinite(norms_np).all():
                raise FloatingPointError(f"Non-finite M3-B update at step {step}")

            elapsed_s = time.monotonic() - t0
            if step == 1:
                jit_step1_s = round(elapsed_s, 2)
            est_cu = (elapsed_s / 3600.0) * cu_rate_per_hr
            vram = _device_vram_gb(jax)
            m_arr = np.asarray(margins, dtype=np.float64)
            l_arr = np.asarray(logits, dtype=np.float64)
            record = dict(
                mode="M3B_FLOW_DPO_LORA",
                step=step,
                loss_total=round(float(np.mean(totals)), 6),
                loss_dpo=round(float(np.mean(dpos)), 6),
                loss_sft=round(float(np.mean(sfts)), 6),
                dpo_acc=round(float(np.mean(accs)), 4),
                implicit_margin_mean=round(float(np.mean(m_arr)), 6),
                implicit_margin_p90=round(float(np.percentile(m_arr, 90)), 6),
                scaled_logit_mean=round(float(np.mean(l_arr)), 4),
                scaled_logit_p90=round(float(np.percentile(l_arr, 90)), 4),
                grad_norm=round(float(norms_np[0]), 6),
                update_norm=round(float(norms_np[1]), 6),
                learning_rate=lr_val,
                vram_in_use_gb=vram["vram_in_use_gb"],
                peak_vram_gb=vram["peak_vram_gb"],
                elapsed_s=round(elapsed_s, 2),
                est_cu=round(est_cu, 4),
            )
            last_record = record
            with log_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            if step == 1 or step % log_every == 0 or step == total_steps:
                print(json.dumps(record), flush=True)

            if step in checkpoint_steps:
                adp_np = _adapter_jax_to_numpy(trainable, adapter_cfg)
                d_norms = compute_adapter_delta_norms(ema_fp32_flat, adp_np)
                checkpoint_delta_norms[f"step-{step:04d}"] = d_norms
                ckpt_meta = dict(record, delta_norms=d_norms)
                ckpt_path = save_incremental_checkpoint(
                    out_dir / f"checkpoints/step-{step:04d}",
                    adp_np,
                    metadata=ckpt_meta,
                )
                saved_ckpts.append(str(ckpt_path))
                print(f"[CKPT DELTA_W step-{step:04d}] {json.dumps(d_norms)}", flush=True)
                if on_checkpoint is not None:
                    on_checkpoint(step, ckpt_path, ckpt_meta)

            if (max_minutes is not None and elapsed_s / 60.0 >= max_minutes) or (
                max_cu is not None and est_cu >= max_cu
            ):
                stop_reason = "budget_or_time_cap"
                if step not in checkpoint_steps:
                    adp_np = _adapter_jax_to_numpy(trainable, adapter_cfg)
                    d_norms = compute_adapter_delta_norms(ema_fp32_flat, adp_np)
                    checkpoint_delta_norms[f"step-{step:04d}"] = d_norms
                    ckpt_path = save_incremental_checkpoint(
                        out_dir / f"checkpoints/step-{step:04d}",
                        adp_np,
                        metadata=dict(record, delta_norms=d_norms),
                    )
                    saved_ckpts.append(str(ckpt_path))
                break

    train_total_s = round(time.monotonic() - t0, 2)
    t_export_start = time.monotonic()
    final_adapter = _adapter_jax_to_numpy(trainable, adapter_cfg)
    export_manifest = export_merged_ema_safetensors(
        ema2000_dir,
        final_adapter,
        out_dir / "merged_ema_safetensors",
        metadata=dict(
            mode="M3B_FLOW_DPO_LORA",
            beta=beta,
            lambda_sft=lambda_sft,
            active_dim_scale=active_dim_scale,
            final_step=last_record["step"],
            stop_reason=stop_reason,
            delta_norms=compute_adapter_delta_norms(ema_fp32_flat, final_adapter),
        ),
    )
    export_s = round(time.monotonic() - t_export_start, 2)
    summary = dict(
        stage="M3B_FLOW_DPO_LORA",
        stop_reason=stop_reason,
        beta=beta,
        lambda_sft=lambda_sft,
        active_dim_scale=active_dim_scale,
        final_record=last_record,
        param_counts=ctx["param_counts"],
        dpo_episode_pairs=dpo_manifest["episode_pairs_total"],
        dpo_aligned_query_pairs=dpo_manifest["aligned_query_pairs_total"],
        dpo_manifest_sha256=dpo_manifest["manifest_sha256"],
        saved_checkpoints=saved_ckpts,
        checkpoint_delta_norms=checkpoint_delta_norms,
        timings_s=dict(
            model_load_s=model_load_s,
            pool_preload_s=pool_preload_s,
            jit_step1_s=jit_step1_s,
            train_steps_2_to_end_s=round(train_total_s - (jit_step1_s or 0.0), 2),
            train_total_s=train_total_s,
            fp32_merge_export_s=export_s,
        ),
        export_dir=str(out_dir / "merged_ema_safetensors"),
        export_sha256=export_manifest["export_sha256"],
        modified_leaves=export_manifest["modified_leaves"],
        max_abs_delta_overall=export_manifest["max_abs_delta_overall"],
    )
    _atomic_save(out_dir / "m3b_summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("rft", "dpo"), required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--project-root", default=ROOT, type=Path)
    parser.add_argument("--runtime-root", required=True, type=Path)
    parser.add_argument("--base-params", required=True, type=Path)
    parser.add_argument("--ema2000-dir", required=True, type=Path)
    parser.add_argument("--clean150-h5", required=True, type=Path)
    parser.add_argument("--m2-root", required=True, type=Path)
    parser.add_argument("--m1-root", required=True, type=Path)
    parser.add_argument("--subset", default=DEFAULT_SUBSET, type=Path)
    parser.add_argument("--rank", type=int, default=DEFAULT_LORA_RANK)
    parser.add_argument("--alpha", type=float, default=DEFAULT_LORA_ALPHA)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--peak-lr", type=float, default=1e-5)
    parser.add_argument("--end-lr", type=float, default=1e-6)
    parser.add_argument("--beta", type=float, default=150.0)
    parser.add_argument("--lambda-sft", type=float, default=1.0)
    parser.add_argument("--active-dim-scale", type=float, default=1.0)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--max-cu", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.mode == "rft":
        res = run_rft_training(
            output_dir=args.output_dir,
            project_root=args.project_root,
            runtime_root=args.runtime_root,
            base_params=args.base_params,
            ema2000_dir=args.ema2000_dir,
            clean150_h5=args.clean150_h5,
            m2_root=args.m2_root,
            m1_root=args.m1_root,
            subset_path=args.subset,
            rank=args.rank,
            alpha=args.alpha,
            total_steps=args.steps or 250,
            warmup_steps=args.warmup_steps,
            peak_lr=args.peak_lr,
            end_lr=args.end_lr,
            max_minutes=args.max_minutes,
            max_cu=args.max_cu,
            seed=args.seed,
        )
    else:
        res = run_dpo_training(
            output_dir=args.output_dir,
            project_root=args.project_root,
            runtime_root=args.runtime_root,
            base_params=args.base_params,
            ema2000_dir=args.ema2000_dir,
            clean150_h5=args.clean150_h5,
            m2_root=args.m2_root,
            m1_root=args.m1_root,
            subset_path=args.subset,
            rank=args.rank,
            alpha=args.alpha,
            beta=args.beta,
            lambda_sft=args.lambda_sft,
            active_dim_scale=args.active_dim_scale,
            total_steps=args.steps or 200,
            warmup_steps=args.warmup_steps,
            peak_lr=args.peak_lr,
            end_lr=args.end_lr,
            max_minutes=args.max_minutes,
            max_cu=args.max_cu,
            seed=args.seed,
        )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

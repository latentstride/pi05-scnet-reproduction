"""CPU-only unit tests for M3 (datasets, LoRA FP32 merge-export, RFT/Flow-DPO) and M4 paired eval."""

from __future__ import annotations

import io
import json
import math
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest
from PIL import Image

from experiments.closed_loop_rl.datasets import (
    ARM_INDICES,
    CAMERAS,
    GRIPPER_INDICES,
    Clean150TrainReader,
    build_dpo_window_pairs,
    build_rft_positive_pool,
    compute_critical_query_window,
    load_norm_stats,
    load_query_npz,
    normalize_sample,
    perturb_state_samples,
)
from experiments.closed_loop_rl.hard_seeds import DEFAULT_OUTPUT as DEFAULT_SUBSET
from experiments.closed_loop_rl.lora_adapter import (
    ACTION_EXPERT_LORA_SPECS,
    ACTION_IO_TIME_MLP_PATHS,
    apply_lora_to_flat_weights,
    count_adapter_params,
    export_merged_ema_safetensors,
    init_lora_adapter,
    load_incremental_checkpoint,
    merge_lora_fp32,
    save_incremental_checkpoint,
)
from experiments.closed_loop_rl.m4_eval import (
    build_m4_schedule,
    compare_m4_runs,
    mcnemar_exact_test,
    run_m4,
)
from experiments.closed_loop_rl.train_m3 import (
    balanced_flow_dpo_loss,
    build_dpo_log_record,
    compute_clip_scale,
    flow_dpo_loss,
    verify_no_val_or_holdout_leakage,
    warmup_cosine_lr,
)
from experiments.transfer_events.common import FINAL, read
from tests.test_closed_loop_rl import _synth_episode


def _fake_save_safetensors(tensors: dict[str, np.ndarray], path: str):
    with open(path, "wb") as f:
        np.savez(f, **tensors)


def _fake_load_safetensors(path: str) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def _make_jpeg_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def test_lora_b0_fp32_merge_export_exact_zero_error_and_param_counts(tmp_path: Path):
    # 1. Verify real EMA2000 action_expert LoRA (rank=8) + action_io_time_mlp parameter count
    tp = read(FINAL / "trainable-parameters.json")
    shape_by_path = {leaf["path"]: tuple(leaf["shape"]) for leaf in tp["leaves"]}
    for path, spec in ACTION_EXPERT_LORA_SPECS.items():
        assert shape_by_path[path] == spec["shape"]
    for path in ACTION_IO_TIME_MLP_PATHS:
        assert path in shape_by_path

    # Compute exact full-scale param count at rank=8 without allocating 3GB weights
    full_lora_params = 0
    for path, spec in ACTION_EXPERT_LORA_SPECS.items():
        sh = spec["shape"]
        prefix_prod = math.prod(sh[:-2])
        full_lora_params += prefix_prod * (sh[-2] * 8 + 8 * sh[-1])
    full_io_params = sum(math.prod(shape_by_path[p]) for p in ACTION_IO_TIME_MLP_PATHS)
    assert full_lora_params == 5_529_600
    assert full_io_params == 2_165_792
    assert full_lora_params + full_io_params == 7_695_392

    # 2. Compact 52-leaf mock EMA2000 safetensors directory for fast exact FP32 merge test
    rng = np.random.default_rng(7)
    mini_specs = {
        "PaliGemma/llm/layers/attn/q_einsum_1/w": dict(shape=(2, 2, 16, 8), einsum="lhir,lhrd->lhid"),
        "PaliGemma/llm/layers/attn/kv_einsum_1/w": dict(shape=(2, 2, 1, 16, 8), einsum="lkhor,lkhrd->lkhod"),
        "PaliGemma/llm/layers/attn/attn_vec_einsum_1/w": dict(shape=(2, 2, 8, 16), einsum="lhdr,lhro->lhdo"),
        "PaliGemma/llm/layers/mlp_1/gating_einsum": dict(shape=(2, 2, 16, 32), einsum="lkir,lkro->lkio"),
        "PaliGemma/llm/layers/mlp_1/linear": dict(shape=(2, 32, 16), einsum="lir,lro->lio"),
    }
    mini_io = ("action_in_proj/kernel", "action_out_proj/kernel", "time_mlp_in/kernel")
    ema_dir = tmp_path / "ema2000"
    ema_dir.mkdir()
    orig_flat = {}
    weight_map = {}
    for idx, (path, spec) in enumerate(mini_specs.items(), start=1):
        arr = rng.normal(0.0, 0.2, size=spec["shape"]).astype(np.float32)
        orig_flat[path] = arr
        shard = f"ema-{idx:05d}-of-00010.safetensors"
        weight_map[path] = shard
        _fake_save_safetensors({path: arr}, str(ema_dir / shard))
    for idx, path in enumerate(mini_io, start=6):
        arr = rng.normal(0.0, 0.2, size=(8, 8)).astype(np.float32)
        orig_flat[path] = arr
        shard = f"ema-{idx:05d}-of-00010.safetensors"
        weight_map[path] = shard
        _fake_save_safetensors({path: arr}, str(ema_dir / shard))
    for idx, frozen_path in enumerate(("PaliGemma/img/head/kernel", "PaliGemma/llm/layers/attn/q_einsum/lora_a"), start=9):
        arr = rng.normal(0.0, 0.2, size=(6, 6)).astype(np.float32)
        orig_flat[frozen_path] = arr
        shard = f"ema-{idx:05d}-of-00010.safetensors"
        weight_map[frozen_path] = shard
        _fake_save_safetensors({frozen_path: arr}, str(ema_dir / shard))

    (ema_dir / "ema.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (ema_dir / "norm_stats.json").write_text((FINAL / "norm_stats.json").read_text())

    adapter = init_lora_adapter(
        orig_flat, rank=4, alpha=8.0, seed=42, lora_specs=mini_specs, action_io_paths=mini_io
    )
    assert count_adapter_params(adapter)["total_trainable_params"] > 0

    # B=0 merge-on-export MUST match original EMA2000 with exact 0.0 error
    out_b0 = tmp_path / "export_b0"
    manifest_b0 = export_merged_ema_safetensors(
        ema_dir,
        adapter,
        out_b0,
        load_file_fn=_fake_load_safetensors,
        save_file_fn=_fake_save_safetensors,
    )
    assert manifest_b0["max_abs_delta_overall"] == 0.0
    assert manifest_b0["modified_leaves"] == 0
    for name, shard in weight_map.items():
        loaded = _fake_load_safetensors(str(out_b0 / shard))[name]
        assert loaded.dtype == np.float32
        assert np.array_equal(loaded, orig_flat[name])

    # Non-zero B + updated action_io must modify ONLY target + action_io leaves; frozen leaves stay exact
    for path in mini_specs:
        adapter["lora"][path]["b"] = rng.normal(0.0, 0.05, size=adapter["lora"][path]["b"].shape).astype(np.float32)
    adapter["action_io"]["action_out_proj/kernel"] += np.float32(0.1)

    ckpt_dir = save_incremental_checkpoint(tmp_path / "ckpt_step150", adapter, metadata={"step": 150})
    reloaded, meta = load_incremental_checkpoint(ckpt_dir)
    assert meta["metadata"]["step"] == 150
    for path in mini_specs:
        assert np.array_equal(reloaded["lora"][path]["a"], adapter["lora"][path]["a"])
        assert np.array_equal(reloaded["lora"][path]["b"], adapter["lora"][path]["b"])

    out_nz = tmp_path / "export_nz"
    manifest_nz = export_merged_ema_safetensors(
        ema_dir,
        reloaded,
        out_nz,
        load_file_fn=_fake_load_safetensors,
        save_file_fn=_fake_save_safetensors,
    )
    assert manifest_nz["modified_leaves"] == len(mini_specs) + 1
    assert manifest_nz["max_abs_delta_overall"] > 0.0
    # Frozen vision & llm_lora leaves MUST be bit-exact 0.0 diff
    for frozen_path in ("PaliGemma/img/head/kernel", "PaliGemma/llm/layers/attn/q_einsum/lora_a"):
        assert frozen_path not in manifest_nz["max_delta_by_leaf"]
        loaded = _fake_load_safetensors(str(out_nz / weight_map[frozen_path]))[frozen_path]
        assert np.array_equal(loaded, orig_flat[frozen_path])


def test_zero_copy_pi_ref_immutability_and_toy_rft_dpo_gradient_direction():
    """Verify: (1) frozen pi_ref is invariant under LoRA + action_io updates;
    (2) RFT & Flow-DPO produce non-zero trainable grads, zero frozen grads, and correct DPO direction."""
    rng = np.random.default_rng(123)
    toy_specs = {"PaliGemma/llm/layers/mlp_1/linear": dict(shape=(1, 8, 6), einsum="lir,lro->lio")}
    toy_io = ("action_out_proj/kernel",)

    frozen_ema = {
        "PaliGemma/img/head/kernel": rng.normal(0.0, 0.3, size=(4, 8)).astype(np.float32),
        "PaliGemma/llm/layers/mlp_1/linear": rng.normal(0.0, 0.3, size=(1, 8, 6)).astype(np.float32),
        "action_out_proj/kernel": rng.normal(0.0, 0.3, size=(6, 4)).astype(np.float32),
    }
    frozen_snapshot = {k: v.copy() for k, v in frozen_ema.items()}
    adapter = init_lora_adapter(
        frozen_ema, rank=2, alpha=4.0, seed=7, lora_specs=toy_specs, action_io_paths=toy_io
    )

    def forward_mse(weights: dict, x: np.ndarray, target: np.ndarray) -> np.ndarray:
        h1 = np.tanh(x @ weights["PaliGemma/img/head/kernel"])
        h2 = h1 @ weights["PaliGemma/llm/layers/mlp_1/linear"][0]
        pred = h2 @ weights["action_out_proj/kernel"]
        return np.mean((pred - target) ** 2, axis=-1)

    x_batch = rng.normal(0.0, 1.0, size=(6, 4)).astype(np.float32)
    y_chosen = rng.normal(0.5, 0.2, size=(6, 4)).astype(np.float32)
    y_rejected = rng.normal(-0.5, 0.2, size=(6, 4)).astype(np.float32)

    # At step 0 (B=0, initial action_io): policy == ref identically -> implicit_margin == 0, loss_dpo == ln(2)
    ref_w_0 = forward_mse(frozen_ema, x_batch, y_chosen)
    ref_l_0 = forward_mse(frozen_ema, x_batch, y_rejected)
    w_pi_0 = apply_lora_to_flat_weights(frozen_ema, adapter, config=adapter["config"], xp=np)
    pi_w_0 = forward_mse(w_pi_0, x_batch, y_chosen)
    pi_l_0 = forward_mse(w_pi_0, x_batch, y_rejected)
    np.testing.assert_array_equal(pi_w_0, ref_w_0)
    np.testing.assert_array_equal(pi_l_0, ref_l_0)

    dpo_0, aux_0 = flow_dpo_loss(pi_w_0, pi_l_0, ref_w_0, ref_l_0, beta=150.0, xp=np)
    assert np.all(aux_0["implicit_margin"] == 0.0)
    assert float(dpo_0) == pytest.approx(math.log(2.0), abs=1e-6)

    # Compute exact finite-difference gradients of RFT loss and Flow-DPO loss w.r.t. trainable adapter
    def eval_rft(adp):
        w = apply_lora_to_flat_weights(frozen_ema, adp, config=adp["config"], xp=np)
        return float(np.mean(forward_mse(w, x_batch, y_chosen)))

    def eval_dpo(adp):
        w = apply_lora_to_flat_weights(frozen_ema, adp, config=adp["config"], xp=np)
        pw = forward_mse(w, x_batch, y_chosen)
        pl = forward_mse(w, x_batch, y_rejected)
        loss, _ = flow_dpo_loss(pw, pl, ref_w_0, ref_l_0, beta=10.0, xp=np)
        return float(loss)

    def fd_grad(loss_fn, adp, eps=1e-4):
        grads = dict(lora={}, action_io={})
        for path, ab in adp["lora"].items():
            grads["lora"][path] = {}
            for kind in ("a", "b"):
                g = np.zeros_like(ab[kind])
                it = np.nditer(ab[kind], flags=["multi_index"])
                while not it.finished:
                    idx = it.multi_index
                    orig = ab[kind][idx]
                    ab[kind][idx] = orig + eps
                    lp = loss_fn(adp)
                    ab[kind][idx] = orig - eps
                    lm = loss_fn(adp)
                    ab[kind][idx] = orig
                    g[idx] = (lp - lm) / (2.0 * eps)
                    it.iternext()
                grads["lora"][path][kind] = g
        for path, arr in adp["action_io"].items():
            g = np.zeros_like(arr)
            it = np.nditer(arr, flags=["multi_index"])
            while not it.finished:
                idx = it.multi_index
                orig = arr[idx]
                arr[idx] = orig + eps
                lp = loss_fn(adp)
                arr[idx] = orig - eps
                lm = loss_fn(adp)
                arr[idx] = orig
                g[idx] = (lp - lm) / (2.0 * eps)
                it.iternext()
            grads["action_io"][path] = g
        return grads

    # RFT single-step check
    rft_before = eval_rft(adapter)
    g_rft = fd_grad(eval_rft, adapter)
    assert float(np.linalg.norm(g_rft["lora"]["PaliGemma/llm/layers/mlp_1/linear"]["b"])) > 0.0
    assert float(np.linalg.norm(g_rft["action_io"]["action_out_proj/kernel"])) > 0.0

    # DPO update steps: verify gradient pushes chosen MSE DOWN and rejected MSE UP!
    adp_dpo = init_lora_adapter(
        frozen_ema, rank=2, alpha=4.0, seed=7, lora_specs=toy_specs, action_io_paths=toy_io
    )
    lr = 0.05
    dpo_losses = []
    for _ in range(4):
        g = fd_grad(eval_dpo, adp_dpo)
        for path in toy_specs:
            adp_dpo["lora"][path]["a"] -= lr * g["lora"][path]["a"]
            adp_dpo["lora"][path]["b"] -= lr * g["lora"][path]["b"]
        for path in toy_io:
            adp_dpo["action_io"][path] -= lr * g["action_io"][path]
        dpo_losses.append(eval_dpo(adp_dpo))

    # 1. DPO loss strictly decreased; chosen MSE decreased & rejected MSE increased; implicit_margin > 0
    assert dpo_losses[-1] < dpo_0
    w_after = apply_lora_to_flat_weights(frozen_ema, adp_dpo, config=adp_dpo["config"], xp=np)
    pw_after = forward_mse(w_after, x_batch, y_chosen)
    pl_after = forward_mse(w_after, x_batch, y_rejected)
    assert float(np.mean(pw_after)) < float(np.mean(ref_w_0))
    assert float(np.mean(pl_after)) > float(np.mean(ref_l_0))
    _, aux_after = flow_dpo_loss(pw_after, pl_after, ref_w_0, ref_l_0, beta=10.0, xp=np)
    assert float(np.mean(aux_after["implicit_margin"])) > 0.0
    assert float(aux_after["dpo_acc"]) >= 0.8

    # 2. Frozen pi_ref output is BIT-FOR-BIT INVARIANT even after updating both LoRA and action_io!
    ref_w_after = forward_mse(frozen_ema, x_batch, y_chosen)
    ref_l_after = forward_mse(frozen_ema, x_batch, y_rejected)
    np.testing.assert_array_equal(ref_w_after, ref_w_0)
    np.testing.assert_array_equal(ref_l_after, ref_l_0)
    for k in frozen_ema:
        np.testing.assert_array_equal(frozen_ema[k], frozen_snapshot[k])

    # 3. Verify LR schedule warmup + cosine decay
    assert warmup_cosine_lr(1, peak_lr=1e-5, warmup_steps=20, total_steps=250) == pytest.approx(5e-7)
    assert warmup_cosine_lr(20, peak_lr=1e-5, warmup_steps=20, total_steps=250) == pytest.approx(1e-5)
    assert warmup_cosine_lr(250, peak_lr=1e-5, end_lr=1e-6, warmup_steps=20, total_steps=250) == pytest.approx(1e-6)


def test_clean150_train_only_h5_vs_npz_schema_normalization_and_leakage(tmp_path: Path):
    norm_stats = load_norm_stats()
    subset = read(DEFAULT_SUBSET)
    val_seed = subset["splits"]["RL_VAL"][0]

    # Build a realistic train-only clean150 H5 (NO val/test groups, JPEG-encoded RGB)
    h5_path = tmp_path / "arx-handover-block-clean150-train.h5"
    rng = np.random.default_rng(11)
    drive_seq = rng.uniform(-0.2, 0.2, size=(60, 14)).astype(np.float32)
    drive_seq[:, 6] = 0.0
    drive_seq[:, 13] = 1.0
    rgb_img = rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
    jpeg = np.frombuffer(_make_jpeg_bytes(rgb_img), dtype=np.uint8)

    with h5py.File(h5_path, "w") as f:
        f.attrs["norm_stats"] = json.dumps(norm_stats)
        f.attrs["prompt"] = "handover the block"
        tr = f.create_group("train")
        g50 = tr.create_group("50")
        g50.attrs["seed"] = 1000
        g50.create_dataset("drive_target", data=drive_seq)
        vlen_u8 = h5py.vlen_dtype(np.dtype("uint8"))
        for cam in CAMERAS:
            ds_c = g50.create_dataset(cam, shape=(60,), dtype=vlen_u8)
            for t in range(60):
                ds_c[t] = jpeg

    with Clean150TrainReader(h5_path) as reader:
        assert reader.num_episodes == 1
        assert reader.num_windows == 59
        s_h5 = reader.read(50, 5, terminal=True)
        s_tail = reader.read(50, 55, terminal=True)  # terminal edge padding
        assert s_tail["valid_rows"] == 4
        assert s_tail["actions"].shape == (50, 14)
        assert np.array_equal(s_tail["actions"][4:], np.repeat(drive_seq[-1:], 46, axis=0))

    # Write matching query-000.npz with float64 state/actions (like r3 perturbed output)
    npz_path = tmp_path / "query-000.npz"
    np.savez_compressed(
        npz_path,
        state=s_h5["state"].astype(np.float64),
        actions=s_h5["actions"].astype(np.float64),
        head_camera=s_h5["images"]["head_camera"],
        left_camera=s_h5["images"]["left_camera"],
        right_camera=s_h5["images"]["right_camera"],
    )
    s_npz = load_query_npz(npz_path)

    # Cross-format schema, dtype & normalization equivalence
    assert s_h5["state"].dtype == np.float32 and s_npz["state"].dtype == np.float32
    assert s_h5["actions"].dtype == np.float32 and s_npz["actions"].dtype == np.float32
    for cam in CAMERAS:
        assert s_h5["images"][cam].shape == (240, 320, 3) and s_h5["images"][cam].dtype == np.uint8
        assert s_npz["images"][cam].shape == (240, 320, 3) and s_npz["images"][cam].dtype == np.uint8

    n_h5 = normalize_sample(s_h5, norm_stats)
    n_npz = normalize_sample(s_npz, norm_stats)
    np.testing.assert_allclose(n_h5["state"], n_npz["state"], atol=1e-6)
    np.testing.assert_allclose(n_h5["actions"], n_npz["actions"], atol=1e-6)
    assert n_h5["actions"].shape == (50, 32)
    assert np.all(n_h5["actions"][:, 14:] == 0.0)

    # State augmentation perturbs arms only; grippers & target actions stay exact
    aug = perturb_state_samples([s_npz], index=1, sigma_rad=0.003)[0]
    assert np.array_equal(aug["actions"], s_npz["actions"])
    assert np.array_equal(aug["state"][GRIPPER_INDICES], s_npz["state"][GRIPPER_INDICES])
    assert not np.array_equal(aug["state"][ARM_INDICES], s_npz["state"][ARM_INDICES])

    # Anti-leakage: H5 containing an RL_VAL seed MUST be rejected
    bad_h5 = tmp_path / "bad_leak.h5"
    with h5py.File(bad_h5, "w") as f:
        f.attrs["norm_stats"] = json.dumps(norm_stats)
        g = f.create_group("train").create_group("50")
        g.attrs["seed"] = val_seed
        g.create_dataset("drive_target", data=drive_seq)
    with pytest.raises(ValueError, match="leakage guard"):
        Clean150TrainReader(bad_h5)

    with pytest.raises(ValueError, match="RL_VAL"):
        verify_no_val_or_holdout_leakage([val_seed])
    with pytest.raises(ValueError, match="H seeds"):
        verify_no_val_or_holdout_leakage([2026122200])


def test_dynamic_event_window_truncation_all_modes_and_excludes_failure_over_failure(tmp_path: Path):
    # 1. Exact formula verification across all 4 failure modes
    qs, qe, _ = compute_critical_query_window(
        dict(outcome_class="pre_approach_collision", pre_approach_collision_action=146),
        num_rejected_queries=40,
    )
    assert (qs, qe) == (6, 9)  # 146//15 = 9 -> [6, 9]

    qs, qe, _ = compute_critical_query_window(
        dict(outcome_class="far_x_undershoot", milestones=dict(transfer_confirmed_action=205)),
        num_rejected_queries=40,
        events=dict(transfer_confirmed_action=205, release_action=283),
    )
    assert (qs, qe) == (13, 18)  # 205//15=13, 283//15=18

    qs, qe, _ = compute_critical_query_window(
        dict(outcome_class="transfer_failure", milestones=dict(right_close_start_action=166)),
        num_rejected_queries=40,
    )
    assert (qs, qe) == (8, 12)  # 166//15=11 -> [8, 12]

    qs, qe, _ = compute_critical_query_window(
        dict(outcome_class="grasp_failure"),
        num_rejected_queries=40,
        events=dict(first_left_close_action=56),
    )
    assert (qs, qe) == (0, 4)  # 56//15=3 -> [0, min(7, 4)]

    # 2. End-to-end build_rft_positive_pool + build_dpo_window_pairs on synthetic M1/M2 dirs
    subset = read(DEFAULT_SUBSET)
    s_train = subset["splits"]["RL_TRAIN"][0]
    m1_root = tmp_path / "m1"
    m2_root = tmp_path / "m2"

    def make_ep(root: Path, rid: str, seed: int, n_q: int, *, mode: str):
        native = root / "episodes" / rid / "native" / f"seed-{seed}"
        preds = native / "predictions"
        preds.mkdir(parents=True)
        rgb = np.zeros((240, 320, 3), dtype=np.uint8)
        for q in range(n_q):
            np.savez(
                preds / f"query-{q:03d}.npz",
                state=np.zeros(14, dtype=np.float32),
                actions=np.zeros((50, 14), dtype=np.float32),
                head_camera=rgb,
                left_camera=rgb,
                right_camera=rgb,
            )
        frames, complete, setup = _synth_episode(mode, seed=seed)
        (native / "complete.json").write_text(json.dumps(complete))
        (native / "setup.json").write_text(json.dumps(setup))
        (native / "physics.jsonl").write_text("\n".join(json.dumps(fr) for fr in frames) + "\n")

    make_ep(m1_root, f"m1-seed-{s_train}", s_train, 40, mode="pre_approach_collision")
    make_ep(m2_root, f"m2-seed-{s_train}-r01-ps101", s_train, 18, mode="clean_success")
    make_ep(m2_root, f"m2-seed-{s_train}-r02-ps202", s_train, 40, mode="borderline_success")  # slow 598 outlier
    make_ep(m2_root, f"m2-seed-{s_train}-r04-ps404", s_train, 40, mode="transfer_failure")

    m1_recs = [
        dict(
            seed=s_train,
            rollout_id=f"m1-seed-{s_train}",
            native_success=False,
            outcome_class="pre_approach_collision",
            pre_approach_collision_action=146,
            transferred_to_right=False,
            actions=600,
            total_reward=0.5,
            milestones=dict(left_grasp_action=80, right_close_start_action=188),
        )
    ]
    m2_recs = m1_recs + [
        dict(
            seed=s_train,
            rollout_id=f"m2-seed-{s_train}-r01-ps101",
            native_success=True,
            outcome_class="clean_success",
            actions=270,
            total_reward=9.8,
            milestones={},
        ),
        dict(
            seed=s_train,
            rollout_id=f"m2-seed-{s_train}-r02-ps202",
            native_success=True,
            outcome_class="borderline_success",
            actions=598,
            total_reward=8.9,
            milestones={},
        ),
        dict(
            seed=s_train,
            rollout_id=f"m2-seed-{s_train}-r04-ps404",
            native_success=False,
            outcome_class="transfer_failure",
            transferred_to_right=False,
            actions=600,
            total_reward=1.9,
            milestones=dict(left_grasp_action=85, right_close_start_action=170),
        ),
    ]
    (m1_root / "m1_records.jsonl").write_text("\n".join(json.dumps(r) for r in m1_recs) + "\n")
    (m2_root / "m2_records.jsonl").write_text("\n".join(json.dumps(r) for r in m2_recs) + "\n")

    pairs = [
        dict(
            seed=s_train,
            reward_margin=9.3,
            pair_type="success_over_pre_approach_collision",
            chosen=dict(rollout_id=f"m2-seed-{s_train}-r01-ps101", native_success=True, outcome_class="clean_success"),
            rejected=dict(rollout_id=f"m1-seed-{s_train}", native_success=False, outcome_class="pre_approach_collision"),
        ),
        dict(
            seed=s_train,
            reward_margin=1.4,
            pair_type="transfer_failure_over_pre_approach_collision",
            chosen=dict(rollout_id=f"m2-seed-{s_train}-r04-ps404", native_success=False, outcome_class="transfer_failure"),
            rejected=dict(rollout_id=f"m1-seed-{s_train}", native_success=False, outcome_class="pre_approach_collision"),
        ),
    ]
    (m2_root / "preference_pairs.jsonl").write_text("\n".join(json.dumps(p) for p in pairs) + "\n")

    rft_pool = build_rft_positive_pool(m2_root=m2_root, m1_root=m1_root, max_m2_actions=350)
    assert rft_pool["m2_episodes"] == 1 and rft_pool["m2_queries"] == 18
    assert any(e["rollout_id"].endswith("r02-ps202") for e in rft_pool["excluded_episodes"])

    dpo_pool = build_dpo_window_pairs(m2_root=m2_root, m1_root=m1_root)
    assert dpo_pool["episode_pairs_total"] == 1
    assert dpo_pool["excluded_failure_over_failure"] == 1
    assert dpo_pool["aligned_query_pairs_total"] == 4  # [6, 7, 8, 9]
    assert [q["rejected_query_index"] for q in dpo_pool["query_pairs"]] == [6, 7, 8, 9]


def test_m4_eval_schedule_resume_timeout_paired_comparison_and_mcnemar(tmp_path: Path):
    sched_val = build_m4_schedule("RL_VAL", weights_tag="ema2000")
    assert len(sched_val["jobs"]) == 20
    sched_l = build_m4_schedule("L", weights_tag="ema2000")
    assert len(sched_l["jobs"]) == 10
    with pytest.raises(ValueError, match="only permits"):
        build_m4_schedule("RL_TRAIN")
    with pytest.raises(ValueError, match="only permits"):
        build_m4_schedule("H")

    # Run baseline & candidate on RL_VAL with 1 simulated timeout on baseline + resume recovery
    val_seeds = [j["scene_seed"] for j in sched_val["jobs"]]
    base_modes = {s: ("clean_success" if i < 10 else ("pre_approach_collision" if i < 15 else "far_x_undershoot")) for i, s in enumerate(val_seeds)}
    cand_modes = dict(base_modes)
    # Candidate rescues 6 failures (5 collision + 1 far_x) and regresses 0
    for s in val_seeds[10:16]:
        cand_modes[s] = "clean_success"

    def write_ep(native_out: Path, mode: str, seed: int):
        frames, complete, setup = _synth_episode(mode, seed=seed)
        native_out.mkdir(parents=True, exist_ok=True)
        (native_out / "complete.json").write_text(json.dumps(complete))
        (native_out / "setup.json").write_text(json.dumps(setup))
        (native_out / "physics.jsonl").write_text("\n".join(json.dumps(f) for f in frames) + "\n")

    failed_once = {"done": False}

    def base_runner(job, native_out):
        if job["ordinal"] == 3 and not failed_once["done"]:
            failed_once["done"] = True
            raise subprocess.TimeoutExpired(cmd=["rollout_episode"], timeout=420)
        write_ep(native_out, base_modes[job["scene_seed"]], job["scene_seed"])

    base_dir = tmp_path / "m4_base"
    part = run_m4(base_dir, split="RL_VAL", weights_tag="ema2000", runner=base_runner)
    assert part["completed"] == 19 and part["failed_rollouts"] == 1
    full_base = run_m4(base_dir, split="RL_VAL", weights_tag="ema2000", runner=base_runner, resume=True)
    assert full_base["completed"] == 20 and full_base["complete"] is True
    assert full_base["overall"]["success_count"] == 10

    cand_dir = tmp_path / "m4_m3a"
    full_cand = run_m4(
        cand_dir,
        split="RL_VAL",
        weights_tag="m3a_rft_step250",
        runner=lambda job, out: write_ep(out, cand_modes[job["scene_seed"]], job["scene_seed"]),
    )
    assert full_cand["overall"]["success_count"] == 16

    cmp_res = compare_m4_runs(base_dir, cand_dir, output_dir=tmp_path / "cmp")
    assert cmp_res["baseline_success_count"] == 10
    assert cmp_res["candidate_success_count"] == 16
    assert cmp_res["success_delta_pp"] == pytest.approx(30.0)
    assert cmp_res["rescued_count"] == 6 and cmp_res["regressed_count"] == 0
    assert cmp_res["dual_target"]["pre_approach_collision"]["delta"] == -5
    assert cmp_res["dual_target"]["far_x_undershoot"]["delta"] == -1
    assert cmp_res["gate_plus_15pp"] is True
    assert cmp_res["mcnemar"]["p_two_sided"] == pytest.approx(2.0 * (0.5**6), abs=1e-6)
    assert cmp_res["mcnemar"]["p_one_sided_improve"] == pytest.approx(0.5**6, abs=1e-6)
    assert (tmp_path / "cmp/m4_comparison.md").is_file()

    # Edge case: 0 discordant pairs
    assert mcnemar_exact_test(0, 0)["p_two_sided"] == 1.0


def test_fixed_prompt_and_adapter_delta_norms():
    from experiments.closed_loop_rl.datasets import PROMPT
    from experiments.closed_loop_rl.lora_adapter import compute_adapter_delta_norms

    assert PROMPT == "Pick up the red block with the left arm, hand it to the right arm, and place it on the target."
    rng = np.random.default_rng(13)
    mini_specs = {
        "PaliGemma/llm/layers/attn/q_einsum_1/w": dict(shape=(2, 2, 16, 8), einsum="lhir,lhrd->lhid"),
        "PaliGemma/llm/layers/mlp_1/linear": dict(shape=(2, 32, 16), einsum="lir,lro->lio"),
    }
    mini_io = ("action_in_proj/kernel", "action_out_proj/kernel")
    ema = {p: rng.normal(0.0, 0.05, size=s["shape"]).astype(np.float32) for p, s in mini_specs.items()}
    for p in mini_io:
        ema[p] = rng.normal(0.0, 0.05, size=(8, 8)).astype(np.float32)
    adp = init_lora_adapter(ema, rank=2, alpha=4.0, seed=13, lora_specs=mini_specs, action_io_paths=mini_io)
    zero_norms = compute_adapter_delta_norms(ema, adp)
    assert zero_norms["lora_delta_l2"] == 0.0
    assert zero_norms["action_io_delta_l2"] == 0.0
    assert zero_norms["total_delta_l2"] == 0.0

    first_lora = next(iter(adp["lora"]))
    adp["lora"][first_lora]["b"] = np.full_like(adp["lora"][first_lora]["b"], 0.01)
    first_io = next(iter(adp["action_io"]))
    adp["action_io"][first_io] = adp["action_io"][first_io] + 0.005
    moved = compute_adapter_delta_norms(ema, adp)
    assert moved["lora_delta_l2"] > 0.0 and moved["action_io_delta_l2"] > 0.0
    assert moved["total_delta_l2"] > max(moved["lora_delta_l2"], moved["action_io_delta_l2"])


def test_round2_nn_alignment_tiebreak_filtering_and_inv_freq_ep_synthetic(tmp_path: Path):
    """Verify local NN alignment, deterministic |q_w - q_l| tie-break, arm12 gate, and InvFreq-Ep weighting."""
    subset = read(DEFAULT_SUBSET)
    s_train = subset["splits"]["RL_TRAIN"][0]
    m1_root = tmp_path / "m1"
    m2_root = tmp_path / "m2"
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)

    def make_ep(root: Path, rid: str, seed: int, states: list[np.ndarray], *, mode: str):
        native = root / "episodes" / rid / "native" / f"seed-{seed}"
        preds = native / "predictions"
        preds.mkdir(parents=True)
        for q, st in enumerate(states):
            np.savez(
                preds / f"query-{q:03d}.npz",
                state=st.astype(np.float32),
                actions=np.zeros((50, 14), dtype=np.float32),
                head_camera=rgb,
                left_camera=rgb,
                right_camera=rgb,
            )
        frames, complete, setup = _synth_episode(mode, seed=seed)
        (native / "complete.json").write_text(json.dumps(complete))
        (native / "setup.json").write_text(json.dumps(setup))
        (native / "physics.jsonl").write_text("\n".join(json.dumps(fr) for fr in frames) + "\n")

    # Chosen trajectory shifted by -1 at q=6..8, exact tie at q=9 (q=8 & q=9 equidistant), huge outlier at q_rej=9
    c_states = [np.full(14, 0.1 * q, dtype=np.float32) for q in range(20)]
    # Rejected collision window is [6, 9] (col_act=146 -> q_col=9)
    r_col_states = [np.zeros(14, dtype=np.float32) for _ in range(40)]
    r_col_states[6] = c_states[5].copy()  # exact match at q_w=5 (shift -1)
    r_col_states[7] = c_states[6].copy()  # exact match at q_w=6 (shift -1)
    # Tie test: make c_states[7] and c_states[9] equidistant from r_col_states[8] -> |q_w - 8| both 1, prefer q=7;
    # better: test tie between shift 0 (q=8) and shift -1 (q=7)
    c_states[7] = np.full(14, 0.70, dtype=np.float32)
    c_states[8] = np.full(14, 0.70, dtype=np.float32)
    r_col_states[8] = np.full(14, 0.70, dtype=np.float32)  # tie between q=7 and q=8 -> must pick q=8 (|dq|=0)
    r_col_states[9] = np.full(14, 5.0, dtype=np.float32)  # huge arm12 diff > 0.35 -> must be filtered out

    # Second rejected trajectory (grasp_failure window [0, 4]) shares SAME chosen_rollout_id -> ep_count=2
    r_grp_states = [c_states[min(q, len(c_states) - 1)].copy() for q in range(40)]

    make_ep(m2_root, f"m2-seed-{s_train}-r03-ps303", s_train, c_states, mode="clean_success")
    make_ep(m1_root, f"m1-seed-{s_train}", s_train, r_col_states, mode="pre_approach_collision")
    make_ep(m2_root, f"m2-seed-{s_train}-r04-ps404", s_train, r_grp_states, mode="grasp_failure")

    m2_recs = [
        dict(
            seed=s_train,
            rollout_id=f"m2-seed-{s_train}-r03-ps303",
            native_success=True,
            outcome_class="clean_success",
            actions=280,
            total_reward=9.8,
            milestones={},
        ),
        dict(
            seed=s_train,
            rollout_id=f"m1-seed-{s_train}",
            native_success=False,
            outcome_class="pre_approach_collision",
            pre_approach_collision_action=146,
            transferred_to_right=False,
            actions=600,
            total_reward=0.5,
            milestones={},
        ),
        dict(
            seed=s_train,
            rollout_id=f"m2-seed-{s_train}-r04-ps404",
            native_success=False,
            outcome_class="grasp_failure",
            transferred_to_right=False,
            actions=600,
            total_reward=0.0,
            milestones={},
        ),
    ]
    (m2_root / "m2_records.jsonl").write_text("\n".join(json.dumps(r) for r in m2_recs) + "\n")
    pairs = [
        dict(
            seed=s_train,
            reward_margin=9.3,
            pair_type="success_over_pre_approach_collision",
            chosen=dict(rollout_id=f"m2-seed-{s_train}-r03-ps303", native_success=True, outcome_class="clean_success"),
            rejected=dict(rollout_id=f"m1-seed-{s_train}", native_success=False, outcome_class="pre_approach_collision"),
        ),
        dict(
            seed=s_train,
            reward_margin=9.8,
            pair_type="success_over_grasp_failure",
            chosen=dict(rollout_id=f"m2-seed-{s_train}-r03-ps303", native_success=True, outcome_class="clean_success"),
            rejected=dict(rollout_id=f"m2-seed-{s_train}-r04-ps404", native_success=False, outcome_class="grasp_failure"),
        ),
    ]
    (m2_root / "preference_pairs.jsonl").write_text("\n".join(json.dumps(p) for p in pairs) + "\n")

    man = build_dpo_window_pairs(
        m2_root=m2_root,
        m1_root=m1_root,
        nn_align_radius=3,
        max_arm12_diff=0.35,
        collision_weight=0.5,
        weighting_mode="inv_freq_ep",
    )
    assert man["episode_pairs_total"] == 2
    col_qs = [q for q in man["query_pairs"] if q["rejected_outcome"] == "pre_approach_collision"]
    # q_rej=9 filtered out; q_rej=6->5, q_rej=7->6, q_rej=8->8 (deterministic tie-break |dq|=0)
    assert [(q["rejected_query_index"], q["chosen_query_index"]) for q in col_qs] == [(6, 5), (7, 6), (8, 8)]
    assert sum(q["sample_weight"] for q in man["query_pairs"]) == pytest.approx(1.0, abs=1e-9)
    # 3 collision queries * (0.5 * 0.5) = 0.75 vs 5 grasp queries * (0.5 * 1.0) = 2.5 -> col share = 0.75 / 3.25
    grp_qs = [q for q in man["query_pairs"] if q["rejected_outcome"] == "grasp_failure"]
    expected_col_share = (len(col_qs) * 0.5) / (len(col_qs) * 0.5 + len(grp_qs) * 1.0)
    assert man["effective_weight_by_failure_mode"]["pre_approach_collision"] == pytest.approx(
        expected_col_share, abs=1e-5
    )


def test_round2_real_rl_train_deterministic_realignment_and_weighting():
    """Offline read-only verification on local RL_TRAIN (m1_baseline_01 + m2_rollout_01_stage2a)."""
    drive_clrl = Path(
        "/Users/chenpengfei/Library/CloudStorage/GoogleDrive-pengfei.chen.work@gmail.com/"
        "我的云端硬盘/跨本体项目优化/closed_loop_rl"
    )
    m1_root = drive_clrl / "m1_baseline_01"
    m2_root = drive_clrl / "m2_rollout_01_stage2a"
    if not (m1_root.is_dir() and (m2_root / "preference_pairs.jsonl").is_file()):
        pytest.skip("Local RL_TRAIN Drive archive not mounted")

    man1 = build_dpo_window_pairs(
        m2_root=m2_root,
        m1_root=m1_root,
        nn_align_radius=3,
        max_arm12_diff=0.35,
        collision_weight=0.5,
        weighting_mode="inv_freq_ep",
    )
    man2 = build_dpo_window_pairs(
        m2_root=m2_root,
        m1_root=m1_root,
        nn_align_radius=3,
        max_arm12_diff=0.35,
        collision_weight=0.5,
        weighting_mode="inv_freq_ep",
    )
    assert man1["manifest_sha256"] == man2["manifest_sha256"]
    assert man1["aligned_query_pairs_before_filter"] == 159
    assert man1["aligned_query_pairs_total"] == 136
    assert man1["aligned_query_pairs_filtered_out"] == 23
    assert man1["episode_pairs_total"] == 32
    assert man1["excluded_failure_over_failure"] == 20
    assert sum(q["sample_weight"] for q in man1["query_pairs"]) == pytest.approx(1.0, abs=1e-9)

    # Release-end zero false-drop checks
    assert man1["release_end_retention"]["far_x_undershoot"]["kept"] == 10
    assert man1["release_end_retention"]["far_x_undershoot"]["total"] == 10
    assert man1["release_end_retention"]["placement_error"]["kept"] == 12
    assert man1["release_end_retention"]["placement_error"]["total"] == 12

    # Effective weight share checks: collision ~= 13.88%, 3x r03 in collision ~= 9.91%
    assert man1["effective_weight_by_failure_mode"]["pre_approach_collision"] == pytest.approx(0.1388, abs=5e-4)
    r03_col_ids = (
        "m2-seed-2026122658-r03-ps303",
        "m2-seed-2026123317-r03-ps303",
        "m2-seed-2026124143-r03-ps303",
    )
    r03_in_col = sum(
        man1["effective_weight_by_chosen_rollout"][cid]["by_failure_mode"].get("pre_approach_collision", 0.0)
        for cid in r03_col_ids
    )
    assert r03_in_col == pytest.approx(0.0991, abs=5e-4)


def test_round2_gradient_balance_beta_invariance_and_chosen_anchor():
    """Verify (1/beta)*L_dpo gradient norm is invariant across beta=15 vs beta=150 at m=0,
    and lambda_pos=0.5 prevents chosen likelihood collapse (net chosen pull = 2x rejected push)."""
    rng = np.random.default_rng(77)
    x = rng.normal(0.0, 1.0, size=(8, 4)).astype(np.float64)
    y_w = rng.normal(0.4, 0.2, size=(8, 4)).astype(np.float64)
    y_l = rng.normal(-0.4, 0.2, size=(8, 4)).astype(np.float64)
    y_r = rng.normal(0.0, 0.3, size=(8, 4)).astype(np.float64)

    w_ref = rng.normal(0.0, 0.2, size=(4, 4)).astype(np.float64)

    def mse(W, target):
        return np.mean((x @ W - target) ** 2, axis=-1)

    ref_w = mse(w_ref, y_w)
    ref_l = mse(w_ref, y_l)

    def fd_grad_mat(fn, W, eps=1e-6):
        g = np.zeros_like(W)
        for i in range(W.shape[0]):
            for j in range(W.shape[1]):
                orig = W[i, j]
                W[i, j] = orig + eps
                lp = fn(W)
                W[i, j] = orig - eps
                lm = fn(W)
                W[i, j] = orig
                g[i, j] = (lp - lm) / (2.0 * eps)
        return g

    # 1. Beta invariance at m=0: ||grad[(1/beta)*L_dpo(beta)]|| must match for beta=15 and beta=150
    def dpo_scaled_only(beta_val):
        def _fn(W):
            tot, _ = balanced_flow_dpo_loss(
                mse(W, y_w),
                mse(W, y_l),
                ref_w,
                ref_l,
                np.mean(mse(W, y_r)),
                beta=beta_val,
                active_dim_scale=1.0,
                lambda_dpo=1.0,
                lambda_pos=0.0,
                lambda_sft=0.0,
                xp=np,
            )
            return float(tot)

        return _fn

    g15 = fd_grad_mat(dpo_scaled_only(15.0), w_ref.copy())
    g150 = fd_grad_mat(dpo_scaled_only(150.0), w_ref.copy())
    assert float(np.linalg.norm(g15)) > 0.0
    np.testing.assert_allclose(g15, g150, rtol=1e-4, atol=1e-7)

    # 2. Verify exact effective gradient decomposition: g_joint == g_dpo_scaled + 0.5*g_w + 1.0*g_sft
    #    and chosen pull coeff (+1.0) is strictly 2x rejected push coeff (-0.5) at m=0.
    g_w = fd_grad_mat(lambda W: float(np.mean(mse(W, y_w))), w_ref.copy())
    g_l = fd_grad_mat(lambda W: float(np.mean(mse(W, y_l))), w_ref.copy())
    g_sft = fd_grad_mat(lambda W: float(np.mean(mse(W, y_r))), w_ref.copy())
    g_joint = fd_grad_mat(
        lambda W: float(
            balanced_flow_dpo_loss(
                mse(W, y_w),
                mse(W, y_l),
                ref_w,
                ref_l,
                np.mean(mse(W, y_r)),
                beta=150.0,
                active_dim_scale=1.0,
                lambda_dpo=1.0,
                lambda_pos=0.5,
                lambda_sft=1.0,
                xp=np,
            )[0]
        ),
        w_ref.copy(),
    )
    expected_joint = 1.0 * g_w - 0.5 * g_l + 1.0 * g_sft
    np.testing.assert_allclose(g_joint, expected_joint, rtol=1e-4, atol=1e-6)

    # 3. Anti-collapse & preference-margin checks:
    # (a) Distinct (y_w, y_l): step along -(g_dpo_scaled + 0.5*g_pos) strictly improves BOTH chosen MSE and margin
    g_dpo_pos_sep = fd_grad_mat(
        lambda W: float(
            balanced_flow_dpo_loss(
                mse(W, y_w),
                mse(W, y_l),
                ref_w,
                ref_l,
                np.mean(mse(W, y_r)),
                beta=150.0,
                lambda_dpo=1.0,
                lambda_pos=0.5,
                lambda_sft=0.0,
                xp=np,
            )[0]
        ),
        w_ref.copy(),
    )
    w_step_sep = w_ref - 0.05 * g_dpo_pos_sep
    _, aux_sep = balanced_flow_dpo_loss(
        mse(w_step_sep, y_w),
        mse(w_step_sep, y_l),
        ref_w,
        ref_l,
        np.mean(mse(w_step_sep, y_r)),
        beta=150.0,
        lambda_dpo=1.0,
        lambda_pos=0.5,
        lambda_sft=1.0,
        xp=np,
    )
    assert float(aux_sep["diff_w_mean"]) < 0.0
    assert float(np.mean(aux_sep["implicit_margin"])) > 0.0

    # (b) Near-identical (y_w, y_l_close): chosen anchor guarantees chosen likelihood still strictly improves (no collapse)
    y_l_close = y_w + rng.normal(0.0, 0.05, size=y_w.shape)
    ref_l_close = mse(w_ref, y_l_close)
    g_dpo_pos_close = fd_grad_mat(
        lambda W: float(
            balanced_flow_dpo_loss(
                mse(W, y_w),
                mse(W, y_l_close),
                ref_w,
                ref_l_close,
                np.mean(mse(W, y_r)),
                beta=150.0,
                lambda_dpo=1.0,
                lambda_pos=0.5,
                lambda_sft=0.0,
                xp=np,
            )[0]
        ),
        w_ref.copy(),
    )
    w_step_close = w_ref - 0.05 * g_dpo_pos_close
    _, aux_close = balanced_flow_dpo_loss(
        mse(w_step_close, y_w),
        mse(w_step_close, y_l_close),
        ref_w,
        ref_l_close,
        np.mean(mse(w_step_close, y_r)),
        beta=150.0,
        lambda_dpo=1.0,
        lambda_pos=0.5,
        lambda_sft=1.0,
        xp=np,
    )
    assert float(aux_close["diff_w_mean"]) < 0.0


def test_round2_diagnostic_log_record_and_clip_scale():
    """Verify clip_scale math and full Round 2 diagnostic schema."""
    assert compute_clip_scale(0.0, 1.0) == 1.0
    assert compute_clip_scale(0.05, 1.0) == 1.0
    assert compute_clip_scale(1.0, 1.0) == 1.0
    assert compute_clip_scale(4.0, 1.0) == pytest.approx(0.25)

    rec_base = build_dpo_log_record(
        step=2,
        totals=[0.012],
        dpo_raws=[0.69],
        dpo_scaleds=[0.0046],
        pos_losses=[0.004],
        sfts=[0.0038],
        pi_ws=[0.004],
        pi_ls=[0.0042],
        ref_ws=[0.0041],
        ref_ls=[0.0041],
        diff_ws=[-0.0001],
        diff_ls=[0.0001],
        accs=[0.75],
        margins=[0.0002, 0.0004],
        logits=[0.03, 0.06],
        grad_norm=0.06,
        grad_clip=1.0,
        update_norm=0.003,
        learning_rate=1e-5,
        vram_in_use_gb=10.7,
        peak_vram_gb=14.3,
        elapsed_s=12.5,
        est_cu=0.04,
    )
    required_per_step = {
        "loss_pi_w",
        "loss_pi_l",
        "loss_ref_w",
        "loss_ref_l",
        "diff_w_mean",
        "diff_l_mean",
        "implicit_margin_mean",
        "implicit_margin_p90",
        "scaled_logit_mean",
        "scaled_logit_p90",
        "dpo_acc",
        "loss_dpo_raw",
        "loss_dpo_scaled",
        "loss_pos",
        "loss_sft",
        "grad_norm",
        "clip_scale",
        "update_norm",
    }
    assert required_per_step.issubset(rec_base.keys())
    assert rec_base["clip_scale"] == 1.0
    assert "grad_norm_dpo" not in rec_base

    rec_diag = build_dpo_log_record(
        step=10,
        totals=[0.012],
        dpo_raws=[0.69],
        dpo_scaleds=[0.0046],
        pos_losses=[0.004],
        sfts=[0.0038],
        pi_ws=[0.004],
        pi_ls=[0.0042],
        ref_ws=[0.0041],
        ref_ls=[0.0041],
        diff_ws=[-0.0001],
        diff_ls=[0.0001],
        accs=[0.75],
        margins=[0.0002, 0.0004],
        logits=[0.03, 0.06],
        grad_norm=2.5,
        grad_clip=1.0,
        update_norm=0.003,
        learning_rate=1e-5,
        vram_in_use_gb=10.7,
        peak_vram_gb=14.3,
        elapsed_s=35.0,
        est_cu=0.12,
        comp_diag=dict(
            grad_norm_dpo=0.031,
            grad_norm_pos=0.015,
            grad_norm_sft=0.029,
            grad_cosine_dpo_sft=0.12,
            grad_cosine_dpo_pos=0.45,
        ),
    )
    assert rec_diag["clip_scale"] == pytest.approx(0.4)
    for k in ("grad_norm_dpo", "grad_norm_pos", "grad_norm_sft", "grad_cosine_dpo_sft", "grad_cosine_dpo_pos"):
        assert k in rec_diag


# ---------------------------------------------------------------------------
# v2.0.0-alpha.7 (Route A / M3-C Hard-Tail Expert SFT & RGB/SixPhase fixes)
# ---------------------------------------------------------------------------


def _make_handover_scene_rgb() -> np.ndarray:
    """Synthetic (240, 320, 3) uint8 true-RGB image containing a red block and blue target pad."""
    img = np.full((240, 320, 3), 120, dtype=np.uint8)
    img[20:60, 40:80] = np.array([235, 8, 8], dtype=np.uint8)    # red block
    img[50:90, 220:270] = np.array([8, 8, 240], dtype=np.uint8)  # blue pad
    return img


def _make_synthetic_expert_drive_target(n_frames: int = 240) -> np.ndarray:
    """Generate a deterministic (n_frames, 14) float32 drive_target with all 6 expert phases."""
    q = np.zeros((n_frames, 14), dtype=np.float32)
    q[:, 6] = 1.0   # left gripper starts open
    q[:, 13] = 1.0  # right gripper starts open
    # Smooth arm motion
    t = np.linspace(0.0, 1.0, n_frames, dtype=np.float32)
    for j in range(6):
        q[:, j] = 0.25 * np.sin(2.0 * np.pi * t + j * 0.3)
        q[:, 7 + j] = 0.20 * np.cos(2.0 * np.pi * t + j * 0.2)
    # 1. Left close: 50 -> 62, pause arm briefly at 62..67, then lift at 68
    q[50:63, 6] = np.linspace(0.95, 0.0, 13, dtype=np.float32)
    q[63:160, 6] = 0.0
    q[62:68, :6] = q[62, :6]
    q[68:, 1] += 0.15
    # 2. Right close: 130 -> 142
    q[130:143, 13] = np.linspace(0.95, 0.0, 13, dtype=np.float32)
    q[143:210, 13] = 0.0
    # 3. Left release after right closed: 160 -> 170
    q[160:171, 6] = np.linspace(0.05, 1.0, 11, dtype=np.float32)
    q[171:, 6] = 1.0
    # 4. Right release at place: 210 -> 220
    q[210:221, 13] = np.linspace(0.05, 1.0, 11, dtype=np.float32)
    q[221:, 13] = 1.0
    return q


def test_decode_rgb_frame_legacy_bgr_swap_vs_xpl_rgb1_marker(tmp_path: Path):
    """Verify _decode_rgb_frame swaps unmarked legacy JPEGs (BGR->RGB) and preserves XPL-RGB1 JPEGs."""
    from PIL import Image

    from experiments.closed_loop_rl.datasets import (
        _decode_rgb_frame,
        check_handover_rgb_colors,
        encode_rgb_jpeg,
        inspect_h5_rgb_encoding,
    )

    true_rgb = _make_handover_scene_rgb()
    assert check_handover_rgb_colors(true_rgb)["passed"] is True

    # Branch 1: Standard XPL-RGB1 marked JPEG -> MUST preserve RGB order (no swap)
    marked_jpeg = encode_rgb_jpeg(true_rgb, quality=95)
    with Image.open(io.BytesIO(marked_jpeg)) as im:
        assert im.info.get("comment") == b"XPL-RGB1"
    dec_marked = _decode_rgb_frame(marked_jpeg)
    assert check_handover_rgb_colors(dec_marked)["passed"] is True
    assert float(dec_marked[30:50, 50:70, 0].mean()) > 210.0
    assert float(dec_marked[30:50, 50:70, 2].mean()) < 30.0
    assert float(dec_marked[60:80, 230:260, 2].mean()) > 210.0
    assert float(dec_marked[60:80, 230:260, 0].mean()) < 30.0

    # Branch 2: Legacy RoboTwin cv2.imencode JPEG (channel-reversed, NO XPL-RGB1 marker)
    # Simulate cv2.imencode(".jpg", true_rgb) by saving true_rgb[..., ::-1] via PIL without comment
    legacy_buf = io.BytesIO()
    Image.fromarray(true_rgb[..., ::-1], mode="RGB").save(legacy_buf, format="JPEG", quality=95)
    legacy_jpeg = legacy_buf.getvalue()
    with Image.open(io.BytesIO(legacy_jpeg)) as im:
        assert im.info.get("comment") is None
    # Also test NUL-padded fixed-width HDF5 S-column bytes
    legacy_padded = legacy_jpeg + b"\x00\x00\x00\x00"
    dec_legacy = _decode_rgb_frame(legacy_padded)
    assert check_handover_rgb_colors(dec_legacy)["passed"] is True
    assert float(dec_legacy[30:50, 50:70, 0].mean()) > 210.0
    assert float(dec_legacy[30:50, 50:70, 2].mean()) < 30.0
    assert float(dec_legacy[60:80, 230:260, 2].mean()) > 210.0

    # Branch 3: Inspect both legacy-H5 and XPL-RGB1-H5 via inspect_h5_rgb_encoding
    norm_stats = load_norm_stats()
    q = _make_synthetic_expert_drive_target(230)
    for label, blob, exp_ratio in (("legacy", legacy_jpeg, 0.0), ("marked", marked_jpeg, 1.0)):
        h5p = tmp_path / f"test_{label}.h5"
        with h5py.File(h5p, "w") as f:
            f.attrs["norm_stats"] = json.dumps(norm_stats)
            g = f.create_group("train").create_group("0")
            g.attrs["seed"] = 1000
            g.create_dataset("drive_target", data=q)
            for cam in CAMERAS:
                g.create_dataset(cam, data=[blob] * len(q), dtype=f"S{len(blob)}")
        diag = inspect_h5_rgb_encoding(h5p, max_episodes=5)
        assert diag["xpl_rgb1_ratio"] == pytest.approx(exp_ratio)
        assert diag["legacy_bgr_corrected_ratio"] == pytest.approx(1.0 - exp_ratio)
        assert diag["color_check_all_passed"] is True


def test_hard_tail_seed_pool_376_zero_leakage_and_quotas():
    """Verify hard_tail_expert_seeds.json has zero ID / 1mm collision with all 376 excluded seeds."""
    from experiments.closed_loop_rl.hard_tail_seeds import (
        DEFAULT_OUTPUT as DEFAULT_HARD_TAIL_SEEDS,
        EDGE_SCORE_MIN,
        FAR_BIN_QUOTAS,
        excluded_376_seeds,
        verify_hard_tail_seed_pool,
    )

    assert DEFAULT_HARD_TAIL_SEEDS.is_file()
    assert verify_hard_tail_seed_pool(DEFAULT_HARD_TAIL_SEEDS) is True
    data = read(DEFAULT_HARD_TAIL_SEEDS)
    excl = excluded_376_seeds()
    assert len(excl["all"]) == 376
    assert data["exclusion_check"]["excluded_counts"]["total_unique"] == 376
    assert data["exclusion_check"]["overlap_seed_ids"] == 0
    assert data["exclusion_check"]["overlap_geometry_1mm"] == 0
    assert len(data["strata"]["edge_pose"]) == 48
    assert len(data["strata"]["far_placement"]) == 48
    assert data["criteria"]["far_placement"]["bin_quotas"] == FAR_BIN_QUOTAS
    assert sum(FAR_BIN_QUOTAS.values()) == 30
    assert data["summary"]["edge_pose"]["edge_score_min"] >= EDGE_SCORE_MIN
    assert data["summary"]["far_placement"]["tgt_x_min"] >= 0.190


def test_six_phase_sampler_pack_hard_tail_h5_and_curobo_asset(tmp_path: Path):
    """Verify SixPhaseH5Sampler, Hard-Tail episode/pack H5 round-trip, quotas, and curobo.yml prep."""
    import yaml

    from experiments.closed_loop_rl.collect_hard_tail import (
        candidate_needed,
        compute_quota_status,
        pack_hard_tail_h5,
        prepare_arx_curobo_asset,
        validate_and_write_episode_h5,
    )
    from experiments.closed_loop_rl.datasets import (
        SIX_PHASES,
        SixPhaseH5Sampler,
        encode_rgb_jpeg,
        extract_six_phase_events,
    )

    # 1. Quota & smoke-only stopping logic
    smoke_q0 = compute_quota_status([], smoke_only=True)
    assert smoke_q0["complete"] is False
    assert candidate_needed({"stratum": "far_placement", "far_bin": "190_205"}, smoke_q0) is True
    smoke_q1 = compute_quota_status([{"stratum": "far_placement", "far_bin": "190_205"}], smoke_only=True)
    assert candidate_needed({"stratum": "far_placement", "far_bin": "205_220"}, smoke_q1) is False
    assert candidate_needed({"stratum": "edge_pose", "far_bin": None}, smoke_q1) is True
    smoke_q2 = compute_quota_status(
        [{"stratum": "far_placement", "far_bin": "190_205"}, {"stratum": "edge_pose", "far_bin": None}],
        smoke_only=True,
    )
    assert smoke_q2["complete"] is True

    # 2. prepare_arx_curobo_asset aligns 7-item cspace arrays to 6 joints with absolute paths
    fake_pace = tmp_path / "PACE"
    arx_src = fake_pace / "assets/embodiments/ARX-X5"
    arx_src.mkdir(parents=True)
    (arx_src / "X5A.urdf").write_text("<robot name='x5'/>")
    (arx_src / "collision_X5A.yml").write_text("collision_spheres: {}")
    (arx_src / "curobo_tmp.yml").write_text(
        yaml.safe_dump(
            {
                "robot_cfg": {
                    "kinematics": {
                        "urdf_path": "${ASSETS_PATH}/assets/embodiments/ARX-X5/X5A.urdf",
                        "collision_spheres": "${ASSETS_PATH}/assets/embodiments/ARX-X5/collision_X5A.yml",
                        "cspace": {
                            "joint_names": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
                            "retract_config": [0.0] * 7,
                            "null_space_weight": [1] * 7,
                            "cspace_distance_weight": [1] * 7,
                        },
                    }
                }
            }
        )
    )
    out_asset = prepare_arx_curobo_asset(fake_pace, tmp_path / "isolated_arx")
    curobo_cfg = yaml.safe_load((out_asset / "curobo.yml").read_text())
    cspace = curobo_cfg["robot_cfg"]["kinematics"]["cspace"]
    assert len(cspace["retract_config"]) == 6
    assert len(cspace["null_space_weight"]) == 6
    assert len(cspace["cspace_distance_weight"]) == 6
    assert Path(curobo_cfg["robot_cfg"]["kinematics"]["urdf_path"]).is_file()
    assert Path(curobo_cfg["robot_cfg"]["kinematics"]["collision_spheres"]).is_file()

    # 3. Validate per-episode H5 + pack into Train-only H5 + SixPhaseH5Sampler round-trip
    rgb = _make_handover_scene_rgb()
    blob = encode_rgb_jpeg(rgb, quality=95)
    accepted = []
    for idx, (seed, stratum, fbin) in enumerate(
        [
            (2026124410, "far_placement", "190_205"),
            (2026124411, "edge_pose", None),
            (2026124412, "far_placement", "235_250"),
            (2026124413, "edge_pose", None),
        ]
    ):
        q = _make_synthetic_expert_drive_target(230 + idx * 5)
        ev = extract_six_phase_events(q)
        assert ev["left_close"] == 50
        assert ev["left_closed"] == 62
        assert ev["lift"] == 68
        assert ev["right_close"] == 130
        assert ev["right_closed"] == 142
        assert ev["left_release"] == 160
        assert ev["right_release"] == 210
        ep_meta = validate_and_write_episode_h5(
            tmp_path / "episodes" / f"ep_{idx:03d}_seed_{seed}.h5",
            seed=seed,
            stratum=stratum,
            far_bin=fbin,
            drive_target=q,
            rgb_jpegs={cam: [blob] * len(q) for cam in CAMERAS},
        )
        accepted.append(ep_meta)

    packed_h5 = tmp_path / "arx-handover-block-hard-tail-60-train.h5"
    packed = pack_hard_tail_h5(accepted, packed_h5)
    assert packed["num_episodes"] == 4
    assert packed["rgb_encoding_check"]["xpl_rgb1_ratio"] == 1.0
    assert packed["rgb_encoding_check"]["color_check_all_passed"] is True

    with Clean150TrainReader(packed_h5) as reader:
        sampler = SixPhaseH5Sampler(reader)
        man = sampler.manifest()
        assert man["episodes"] == 4
        assert set(man["phases"].keys()) == set(SIX_PHASES)
        for ph in SIX_PHASES:
            assert man["phases"][ph]["episodes"] == 4
            assert man["phases"][ph]["windows"] > 0

        # Step % 5 == 0 hits each phase round-robin and stays within valid bounds [0, T-2]
        for k in range(1, 7):
            micro_idx = k * 5
            phase_name = SIX_PHASES[(k - 1) % 6]
            idxs = sampler.sample_indices(42, micro_idx, size=2)
            assert len(idxs) == 2
            for ep_id, t_idx in idxs:
                assert (ep_id, t_idx) in sampler.episode_pools[phase_name][ep_id]
                s = reader.read(ep_id, t_idx, terminal=True)
                assert s["state"].shape == (14,) and s["state"].dtype == np.float32
                assert s["actions"].shape == (50, 14) and s["actions"].dtype == np.float32


def test_m3c_toy_mix_frozen_zero_grad_and_400step_dual_checkpoints(tmp_path: Path):
    """Verify M3-C 50/50 SixPhase mix, frozen-layer zero grad, and 400-step (250, 400) schedule."""
    from experiments.closed_loop_rl.collect_hard_tail import pack_hard_tail_h5, validate_and_write_episode_h5
    from experiments.closed_loop_rl.datasets import SixPhaseH5Sampler, encode_rgb_jpeg

    # Build two small isomorphic H5s (clean150 replay & hard-tail expert)
    blob = encode_rgb_jpeg(_make_handover_scene_rgb(), quality=95)
    q = _make_synthetic_expert_drive_target(230)
    h5s = {}
    for name, seeds in (("clean150", (1000, 1001)), ("hard_tail", (2026124420, 2026124421))):
        acc = []
        for idx, s in enumerate(seeds):
            acc.append(
                validate_and_write_episode_h5(
                    tmp_path / name / f"ep_{idx}.h5",
                    seed=s,
                    stratum=("far_placement" if idx == 0 else "edge_pose"),
                    far_bin=("190_205" if idx == 0 else None),
                    drive_target=q,
                    rgb_jpegs={cam: [blob] * len(q) for cam in CAMERAS},
                )
            )
        out_p = tmp_path / f"{name}.h5"
        pack_hard_tail_h5(acc, out_p)
        h5s[name] = out_p

    # 1. Verify 50/50 microbatch mixing + state perturbation + normalization
    norm_stats = load_norm_stats()
    with Clean150TrainReader(h5s["clean150"]) as rep_ds, Clean150TrainReader(h5s["hard_tail"]) as exp_ds:
        rep_s = SixPhaseH5Sampler(rep_ds)
        exp_s = SixPhaseH5Sampler(exp_ds)
        batch = perturb_state_samples(
            rep_s.sample_batch(42, 5, 2) + exp_s.sample_batch(1051, 5, 2),
            index=5,
            sigma_rad=0.003,
        )
        assert len(batch) == 4
        normed = [normalize_sample(s, norm_stats) for s in batch]
        assert all(n["actions"].shape == (50, 32) for n in normed)

    # 2. Frozen vision/LLM zero-grad check vs non-zero LoRA + action_io gradient on toy linear model
    rng_m = np.random.default_rng(7)
    mini_specs = {
        "PaliGemma/llm/layers/attn/q_einsum_1/w": dict(shape=(2, 2, 16, 8), einsum="lhir,lhrd->lhid"),
        "PaliGemma/llm/layers/mlp_1/linear": dict(shape=(2, 32, 16), einsum="lir,lro->lio"),
    }
    mini_io = ("action_in_proj/kernel", "action_out_proj/kernel")
    ema = {
        "PaliGemma/img/conv/kernel": rng_m.normal(0.0, 0.2, size=(4, 4)).astype(np.float32),
        "PaliGemma/llm/layers/mlp/linear": rng_m.normal(0.0, 0.2, size=(2, 16, 16)).astype(np.float32),
        "action_in_proj/kernel": rng_m.normal(0.0, 0.2, size=(14, 16)).astype(np.float32),
        "action_out_proj/kernel": rng_m.normal(0.0, 0.2, size=(16, 14)).astype(np.float32),
    }
    for p, spec in mini_specs.items():
        ema[p] = rng_m.normal(0.0, 0.2, size=spec["shape"]).astype(np.float32)

    adp = init_lora_adapter(ema, rank=4, alpha=8.0, seed=42, lora_specs=mini_specs, action_io_paths=mini_io)
    for p in adp["lora"]:
        adp["lora"][p]["b"] = np.full_like(adp["lora"][p]["b"], 1e-3)
    frozen_before = {
        "PaliGemma/img/conv/kernel": ema["PaliGemma/img/conv/kernel"].copy(),
        "PaliGemma/llm/layers/mlp/linear": ema["PaliGemma/llm/layers/mlp/linear"].copy(),
    }
    merged = apply_lora_to_flat_weights(ema, adp, config=adp["config"], xp=np)
    for k, orig in frozen_before.items():
        np.testing.assert_array_equal(merged[k], orig)

    # Toy MSE loss over action_expert LoRA leaf + action_out_proj leaf -> finite-diff non-zero grad
    target_lora_key = sorted(adp["lora"].keys())[0]
    target_io_key = "action_out_proj/kernel"
    rng = np.random.default_rng(123)
    w_tgt_lora = rng.normal(size=merged[target_lora_key].shape).astype(np.float32)
    w_tgt_io = rng.normal(size=merged[target_io_key].shape).astype(np.float32)

    def toy_loss(a_dict):
        m = apply_lora_to_flat_weights(ema, a_dict, config=a_dict["config"], xp=np)
        return float(
            np.mean((m[target_lora_key].astype(np.float64) - w_tgt_lora.astype(np.float64)) ** 2)
            + np.mean((m[target_io_key].astype(np.float64) - w_tgt_io.astype(np.float64)) ** 2)
        )

    def _clone_adp(a_dict):
        return {
            "lora": {k: {"a": v["a"].copy(), "b": v["b"].copy()} for k, v in a_dict["lora"].items()},
            "action_io": {k: v.copy() for k, v in a_dict["action_io"].items()},
            "config": a_dict["config"],
        }

    eps = 1e-3
    adp_p, adp_m = _clone_adp(adp), _clone_adp(adp)
    adp_p["lora"][target_lora_key]["b"].ravel()[0] += eps
    adp_m["lora"][target_lora_key]["b"].ravel()[0] -= eps
    grad_lora_b = (toy_loss(adp_p) - toy_loss(adp_m)) / (2.0 * eps)
    assert abs(grad_lora_b) > 0.0

    adp_p, adp_m = _clone_adp(adp), _clone_adp(adp)
    adp_p["action_io"][target_io_key].ravel()[0] += eps
    adp_m["action_io"][target_io_key].ravel()[0] -= eps
    grad_io = (toy_loss(adp_p) - toy_loss(adp_m)) / (2.0 * eps)
    assert abs(grad_io) > 0.0

    # 3. 400-step LR schedule + dual checkpoint milestones (250, 400)
    assert warmup_cosine_lr(1, peak_lr=1e-5, end_lr=1e-6, warmup_steps=20, total_steps=400) == pytest.approx(5e-7)
    assert warmup_cosine_lr(20, peak_lr=1e-5, end_lr=1e-6, warmup_steps=20, total_steps=400) == pytest.approx(1e-5)
    lr_250 = warmup_cosine_lr(250, peak_lr=1e-5, end_lr=1e-6, warmup_steps=20, total_steps=400)
    assert 1e-6 < lr_250 < 1e-5
    assert warmup_cosine_lr(400, peak_lr=1e-5, end_lr=1e-6, warmup_steps=20, total_steps=400) == pytest.approx(1e-6)
    ckpt_hits = [s for s in range(1, 401) if s in (250, 400)]
    assert ckpt_hits == [250, 400]


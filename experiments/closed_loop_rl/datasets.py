"""Unified M3 data loaders: clean150 train-only H5, M1/M2 query-*.npz, RFT pool, and DPO key windows."""

from __future__ import annotations

import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.closed_loop_rl.hard_seeds import DEFAULT_OUTPUT as DEFAULT_SUBSET
from experiments.closed_loop_rl.hard_seeds import verify_hard_subset
from experiments.closed_loop_rl.reward import SUCCESS_RIGHT_OPEN
from experiments.transfer_events.common import FINAL, ROOT, digest, read, require, save
from experiments.transfer_events.plan import SEEDS

PROMPT = "Pick up the red block with the left arm, hand it to the right arm, and place it on the target."
CAMERAS = ("head_camera", "left_camera", "right_camera")
ARM_INDICES = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12], dtype=np.int32)
GRIPPER_INDICES = np.array([6, 13], dtype=np.int32)
HORIZON = 50
ACTION_DIM_ACTIVE = 14
ACTION_DIM_MODEL = 32
DEFAULT_CHUNK_K = 15
DEFAULT_RFT_MAX_ACTIONS = 350


def _atomic_save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    save(tmp, obj)
    tmp.replace(path)


def _decode_rgb_frame(raw) -> np.ndarray:
    """Decode either raw (240, 320, 3) uint8 RGB array or JPEG-encoded bytes into uint8 RGB."""
    if isinstance(raw, np.ndarray) and raw.ndim == 3 and raw.shape == (240, 320, 3) and raw.dtype == np.uint8:
        return raw
    if isinstance(raw, np.ndarray) and raw.ndim == 1 and raw.dtype == np.uint8:
        raw_bytes = raw.tobytes()
    elif isinstance(raw, (bytes, bytearray, memoryview, np.bytes_)):
        raw_bytes = bytes(raw)
    else:
        arr = np.asarray(raw)
        if arr.ndim == 3 and arr.shape == (240, 320, 3):
            return arr.astype(np.uint8, copy=False)
        raise ValueError(f"Unsupported RGB frame representation: shape={arr.shape}, dtype={arr.dtype}")
    from PIL import Image

    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    require(rgb.shape == (240, 320, 3), f"Unexpected decoded RGB shape {rgb.shape}")
    return rgb


def _resolve_camera_dataset(group, cam_name: str):
    """Locate camera stream inside an H5 episode group across clean150 export layouts."""
    candidates = (
        cam_name,
        f"images/{cam_name}",
        f"rgb/{cam_name}",
        f"observation/{cam_name}",
        f"{cam_name}_rgb",
        cam_name.replace("_camera", ""),
    )
    for key in candidates:
        if key in group:
            return group[key]
    raise KeyError(f"Camera dataset '{cam_name}' not found in H5 group keys={list(group.keys())}")


def load_norm_stats(path: str | Path | None = None) -> dict:
    """Load paired 14D ARX-X5 normalization statistics."""
    p = Path(path) if path is not None else (FINAL / "norm_stats.json")
    stats = read(p)
    for name in ("state", "actions"):
        low, high = stats[name]["q01"], stats[name]["q99"]
        require(len(low) == ACTION_DIM_ACTIVE and len(high) == ACTION_DIM_ACTIVE, f"bad {name} norm_stats len")
    return stats


def normalize_sample(sample: dict, norm_stats: dict, *, pad_dim: int = ACTION_DIM_MODEL) -> dict:
    """Reference 14D->32D quantile normalization matching OpenPI NativePolicy / augmentation.py.

    Arm joints [0..5, 7..12] are converted to deltas relative to `state[ARMS]` before quantile
    normalization into [-1, 1]; grippers [6, 13] remain absolute in [0, 1] then quantile-normalized.
    """
    state = np.asarray(sample["state"], dtype=np.float32)
    actions = np.asarray(sample["actions"], dtype=np.float32)
    require(state.shape == (ACTION_DIM_ACTIVE,) and bool(np.isfinite(state).all()), "bad state14")
    require(actions.shape == (HORIZON, ACTION_DIM_ACTIVE) and bool(np.isfinite(actions).all()), "bad actions50x14")

    s_lo = np.asarray(norm_stats["state"]["q01"], dtype=np.float32)
    s_hi = np.asarray(norm_stats["state"]["q99"], dtype=np.float32)
    a_lo = np.asarray(norm_stats["actions"]["q01"], dtype=np.float32)
    a_hi = np.asarray(norm_stats["actions"]["q99"], dtype=np.float32)

    state_norm = 2.0 * (state - s_lo) / (s_hi - s_lo + 1e-6) - 1.0
    delta_actions = actions.copy()
    delta_actions[:, ARM_INDICES] -= state[ARM_INDICES]
    actions_norm = 2.0 * (delta_actions - a_lo) / (a_hi - a_lo + 1e-6) - 1.0

    if pad_dim > ACTION_DIM_ACTIVE:
        pad_w = pad_dim - ACTION_DIM_ACTIVE
        state_out = np.pad(state_norm, (0, pad_w), mode="constant").astype(np.float32)
        actions_out = np.pad(actions_norm, ((0, 0), (0, pad_w)), mode="constant").astype(np.float32)
    else:
        state_out = state_norm.astype(np.float32)
        actions_out = actions_norm.astype(np.float32)

    images = {cam: _decode_rgb_frame(sample["images"][cam]) for cam in CAMERAS}
    return dict(
        images=images,
        state=state_out,
        actions=actions_out,
        prompt=str(sample.get("prompt", PROMPT)),
    )


def perturb_state_samples(samples: list[dict], index: int, *, sigma_rad: float = 0.003) -> list[dict]:
    """Training-only arm-state Gaussian perturbation (0.003 rad); grippers & target actions unchanged."""
    require(math.isfinite(sigma_rad) and 0.0 <= sigma_rad <= 0.02, "bad state sigma_rad")
    if sigma_rad == 0.0 or not samples:
        return [dict(s, state=np.asarray(s["state"], dtype=np.float32).copy()) for s in samples]
    rng = np.random.default_rng(np.random.SeedSequence([42, int(index), 24011]))
    noise = rng.normal(0.0, sigma_rad, size=(len(samples), len(ARM_INDICES))).astype(np.float32)
    out = []
    for sample, eps in zip(samples, noise, strict=True):
        item = dict(sample)
        st = np.asarray(sample["state"], dtype=np.float32).copy()
        st[ARM_INDICES] += eps
        item["state"] = st
        out.append(item)
    return out


def load_query_npz(path: str | Path, *, prompt: str = PROMPT) -> dict:
    """Load an M1/M2 predictions/query-XXX.npz into the exact clean150 NativePolicy sample schema."""
    p = Path(path)
    with np.load(p) as data:
        state = np.asarray(data["state"], dtype=np.float32)
        actions = np.asarray(data["actions"], dtype=np.float32)
        require(state.shape == (ACTION_DIM_ACTIVE,) and bool(np.isfinite(state).all()), f"bad state in {p}")
        require(actions.shape == (HORIZON, ACTION_DIM_ACTIVE) and bool(np.isfinite(actions).all()), f"bad actions in {p}")
        images = {}
        for cam in CAMERAS:
            rgb = np.asarray(data[cam], dtype=np.uint8)
            require(rgb.shape == (240, 320, 3), f"bad {cam} shape {rgb.shape} in {p}")
            images[cam] = rgb
    return dict(
        images=images,
        state=state,
        actions=actions,
        prompt=prompt,
        valid_rows=HORIZON,
    )


class Clean150TrainReader:
    """Lightweight reader for HF train-only arx-handover-block-clean150-train.h5 (no val/test required).

    Strictly enforces zero seed overlap with RL_VAL and locked holdout H.
    """

    def __init__(
        self,
        h5_path: str | Path,
        *,
        norm_stats_path: str | Path | None = None,
        seed_mapping_path: str | Path | None = None,
        subset_path: str | Path = DEFAULT_SUBSET,
    ):
        import h5py

        self.h5_path = Path(h5_path)
        self.file = h5py.File(self.h5_path, "r")
        if "norm_stats" in self.file.attrs:
            raw_ns = self.file.attrs["norm_stats"]
            self.norm_stats = json.loads(raw_ns.decode() if isinstance(raw_ns, bytes) else str(raw_ns))
        else:
            self.norm_stats = load_norm_stats(norm_stats_path)

        raw_prompt = self.file.attrs.get("prompt", PROMPT)
        self.prompt = raw_prompt.decode() if isinstance(raw_prompt, bytes) else str(raw_prompt)

        # Locate episode groups: either under `train/` or directly at root for flat train-only exports.
        container = self.file["train"] if "train" in self.file else self.file
        self.episodes = {}
        for key in container.keys():
            obj = container[key]
            if isinstance(obj, h5py.Group) and "drive_target" in obj:
                try:
                    ep_id = int(key)
                except ValueError:
                    ep_id = str(key)
                self.episodes[ep_id] = obj
        require(len(self.episodes) > 0, f"No train episodes with drive_target found in {self.h5_path}")

        # Anti-leakage check against RL_VAL and H
        verify_hard_subset(subset_path)
        subset = read(subset_path)
        barred_seeds = set(subset["splits"]["RL_VAL"]) | set(SEEDS["H"])
        train_seeds = self._extract_train_seeds(seed_mapping_path)
        overlap = train_seeds.intersection(barred_seeds)
        require(not overlap, f"Clean150 leakage guard: train seeds overlap RL_VAL/H: {sorted(overlap)}")
        self.train_seeds = sorted(train_seeds)

        self._indices = []
        for ep_id in sorted(self.episodes, key=str):
            n_frames = int(self.episodes[ep_id]["drive_target"].shape[0])
            require(n_frames >= 2, f"Episode {ep_id} too short ({n_frames})")
            for t in range(n_frames - 1):
                self._indices.append((ep_id, t))

    def _extract_train_seeds(self, seed_mapping_path: str | Path | None) -> set[int]:
        seeds = set()
        for ep_id, grp in self.episodes.items():
            if "seed" in grp.attrs:
                seeds.add(int(grp.attrs["seed"]))
            elif "scene_seed" in grp.attrs:
                seeds.add(int(grp.attrs["scene_seed"]))
        if seed_mapping_path is not None and Path(seed_mapping_path).is_file():
            mapping = read(seed_mapping_path)
            if isinstance(mapping, dict):
                for k, v in mapping.items():
                    if isinstance(v, int):
                        seeds.add(v)
                    elif isinstance(v, dict) and "seed" in v:
                        seeds.add(int(v["seed"]))
                    elif k == "train_seeds" and isinstance(v, list):
                        seeds.update(int(x) for x in v)
            elif isinstance(mapping, list):
                for item in mapping:
                    if isinstance(item, dict) and "seed" in item:
                        seeds.add(int(item["seed"]))
        if "train_seeds" in self.file.attrs:
            raw = self.file.attrs["train_seeds"]
            vals = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
            seeds.update(int(x) for x in vals)
        return seeds

    @property
    def num_episodes(self) -> int:
        return len(self.episodes)

    @property
    def num_windows(self) -> int:
        return len(self._indices)

    def indices(self) -> list[tuple]:
        return list(self._indices)

    def read(self, ep_id, t: int, *, terminal: bool = True) -> dict:
        grp = self.episodes[ep_id]
        targets = grp["drive_target"]
        n = int(targets.shape[0])
        require(0 <= t < n - 1, f"frame index {t} out of bounds for ep {ep_id} (n={n})")
        state = np.asarray(targets[t], dtype=np.float32)
        end = min(n, t + 1 + HORIZON)
        future = np.asarray(targets[t + 1 : end], dtype=np.float32)
        valid_rows = int(future.shape[0])
        if valid_rows < HORIZON:
            require(terminal, f"truncated window at ep={ep_id} t={t} with terminal=False")
            pad = np.repeat(future[-1:], HORIZON - valid_rows, axis=0)
            actions = np.concatenate([future, pad], axis=0)
        else:
            actions = future
        images = {cam: _decode_rgb_frame(_resolve_camera_dataset(grp, cam)[t]) for cam in CAMERAS}
        return dict(
            images=images,
            state=state,
            actions=actions.astype(np.float32, copy=False),
            prompt=self.prompt,
            valid_rows=valid_rows,
            episode_id=ep_id,
            frame_index=int(t),
        )

    def sample_batch(self, rng: np.random.Generator, batch_size: int) -> list[dict]:
        idxs = rng.integers(0, len(self._indices), size=int(batch_size))
        return [self.read(*self._indices[int(i)], terminal=True) for i in idxs]

    def close(self):
        if getattr(self, "file", None) is not None:
            self.file.close()
            self.file = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _resolve_episode_native_dir(rec: dict, *, m1_root: Path | None, m2_root: Path | None) -> Path:
    """Resolve an episode's local/Drive native/seed-* directory cleanly across Colab and Mac paths."""
    rid = str(rec["rollout_id"])
    seed = int(rec["seed"])
    candidates = []
    if rid.startswith("m2-") and m2_root is not None:
        candidates.append(Path(m2_root) / "episodes" / rid / "native" / f"seed-{seed}")
    if rid.startswith("m1-") and m1_root is not None:
        candidates.append(Path(m1_root) / "episodes" / rid / "native" / f"seed-{seed}")
    if m2_root is not None:
        candidates.append(Path(m2_root) / "episodes" / rid / "native" / f"seed-{seed}")
    if m1_root is not None:
        candidates.append(Path(m1_root) / "episodes" / rid / "native" / f"seed-{seed}")
    ep_path = rec.get("episode_path")
    if ep_path:
        candidates.append(Path(ep_path))
    for cand in candidates:
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f"Episode native dir not found for {rid} (checked {candidates})")


def _load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def build_rft_positive_pool(
    *,
    m2_root: str | Path,
    m1_root: str | Path,
    subset_path: str | Path = DEFAULT_SUBSET,
    max_m2_actions: int = DEFAULT_RFT_MAX_ACTIONS,
    include_m1_clean: bool = True,
    include_m1_borderline: bool = False,
    output_manifest: str | Path | None = None,
) -> dict:
    """Build verified M3-A RFT positive query pool strictly restricted to RL_TRAIN.

    Default pool:
      - Stage 2A M2 true successes with `actions <= 350` (9 crisp episodes / 169 queries,
        explicitly excluding the 598-step slow outlier `m2-seed-2026123215-r02-ps202`)
      - M1 RL_TRAIN `clean_success` trajectories (4 episodes / 78 queries)
      -> Total: 13 episodes / 247 queries.
    """
    verify_hard_subset(subset_path)
    subset = read(subset_path)
    allowed_train = set(subset["splits"]["RL_TRAIN"])

    m2_root = Path(m2_root)
    m1_root = Path(m1_root)
    m2_recs = _load_jsonl(m2_root / "m2_records.jsonl")
    m1_recs = _load_jsonl(m1_root / "m1_records.jsonl")

    selected_episodes = []
    excluded_episodes = []
    queries = []

    for rec in m2_recs:
        rid = str(rec.get("rollout_id", ""))
        if not rid.startswith("m2-") or not bool(rec.get("native_success")):
            continue
        seed = int(rec["seed"])
        require(seed in allowed_train, f"RFT leakage guard: M2 seed {seed} outside RL_TRAIN")
        actions = int(rec["actions"])
        if actions > max_m2_actions:
            excluded_episodes.append(
                dict(
                    rollout_id=rid,
                    seed=seed,
                    source="m2",
                    actions=actions,
                    reason=f"actions>{max_m2_actions}",
                )
            )
            continue
        native_dir = _resolve_episode_native_dir(rec, m1_root=m1_root, m2_root=m2_root)
        npz_files = sorted((native_dir / "predictions").glob("query-*.npz"))
        require(len(npz_files) > 0, f"No query-*.npz in {native_dir}")
        selected_episodes.append(
            dict(
                rollout_id=rid,
                seed=seed,
                source="m2",
                outcome_class=rec["outcome_class"],
                action_noise_std=float(rec.get("action_noise_std", 0.0)),
                actions=actions,
                num_queries=len(npz_files),
                total_reward=float(rec["total_reward"]),
                native_dir=str(native_dir),
            )
        )
        for q_idx, q_path in enumerate(npz_files):
            queries.append(
                dict(
                    rollout_id=rid,
                    seed=seed,
                    source="m2",
                    query_index=q_idx,
                    npz_path=str(q_path),
                )
            )

    for rec in m1_recs:
        if not bool(rec.get("native_success")):
            continue
        seed = int(rec["seed"])
        require(seed in allowed_train, f"RFT leakage guard: M1 seed {seed} outside RL_TRAIN")
        cls = rec.get("outcome_class")
        keep = (cls == "clean_success" and include_m1_clean) or (
            cls == "borderline_success" and include_m1_borderline
        )
        rid = str(rec.get("rollout_id", f"m1-seed-{seed}"))
        if not keep:
            excluded_episodes.append(
                dict(
                    rollout_id=rid,
                    seed=seed,
                    source="m1",
                    actions=int(rec["actions"]),
                    reason=f"outcome_class={cls}",
                )
            )
            continue
        native_dir = _resolve_episode_native_dir(rec, m1_root=m1_root, m2_root=m2_root)
        npz_files = sorted((native_dir / "predictions").glob("query-*.npz"))
        require(len(npz_files) > 0, f"No query-*.npz in {native_dir}")
        selected_episodes.append(
            dict(
                rollout_id=rid,
                seed=seed,
                source="m1",
                outcome_class=cls,
                action_noise_std=0.0,
                actions=int(rec["actions"]),
                num_queries=len(npz_files),
                total_reward=float(rec["total_reward"]),
                native_dir=str(native_dir),
            )
        )
        for q_idx, q_path in enumerate(npz_files):
            queries.append(
                dict(
                    rollout_id=rid,
                    seed=seed,
                    source="m1",
                    query_index=q_idx,
                    npz_path=str(q_path),
                )
            )

    manifest = dict(
        stage="M3A_RFT_POSITIVE_POOL",
        subset_sha256=subset["manifest_sha256"],
        max_m2_actions=int(max_m2_actions),
        include_m1_clean=bool(include_m1_clean),
        include_m1_borderline=bool(include_m1_borderline),
        m2_episodes=sum(e["source"] == "m2" for e in selected_episodes),
        m2_queries=sum(e["num_queries"] for e in selected_episodes if e["source"] == "m2"),
        m1_episodes=sum(e["source"] == "m1" for e in selected_episodes),
        m1_queries=sum(e["num_queries"] for e in selected_episodes if e["source"] == "m1"),
        total_episodes=len(selected_episodes),
        total_queries=len(queries),
        episodes=selected_episodes,
        excluded_episodes=excluded_episodes,
        queries=queries,
    )
    manifest["manifest_sha256"] = digest(manifest)
    if output_manifest is not None:
        _atomic_save(output_manifest, manifest)
    return manifest


def extract_failure_event_actions(rec: dict, native_dir: Path | None) -> dict:
    """Extract release_action and first_left_close_action from physics.jsonl when needed."""
    ms = rec.get("milestones") or {}
    cls = rec.get("outcome_class")
    release_action = None
    first_left_close_action = None

    pfile = (native_dir / "physics.jsonl") if native_dir is not None else None
    need_release = cls in ("far_x_undershoot", "placement_error") and bool(rec.get("transferred_to_right"))
    need_grasp = cls == "grasp_failure"

    if pfile is not None and pfile.is_file() and (need_release or need_grasp):
        xfer_act = ms.get("transfer_confirmed_action")
        with pfile.open() as f:
            for line in f:
                if not line.strip():
                    continue
                fr = json.loads(line)
                a = fr.get("action_index")
                if a is None:
                    continue
                if need_release and release_action is None and xfer_act is not None and a >= xfer_act:
                    if float(fr["drive"][13]) > SUCCESS_RIGHT_OPEN:
                        release_action = int(a)
                if need_grasp and first_left_close_action is None:
                    if float(fr["drive"][6]) < SUCCESS_RIGHT_OPEN:
                        first_left_close_action = int(a)
                if (not need_release or release_action is not None) and (
                    not need_grasp or first_left_close_action is not None
                ):
                    break

    return dict(
        pre_approach_collision_action=rec.get("pre_approach_collision_action"),
        left_grasp_action=ms.get("left_grasp_action"),
        right_close_start_action=ms.get("right_close_start_action"),
        right_closed_action=ms.get("right_closed_action"),
        transfer_confirmed_action=ms.get("transfer_confirmed_action"),
        release_action=release_action,
        first_left_close_action=first_left_close_action,
    )


def compute_critical_query_window(
    rec: dict,
    *,
    num_rejected_queries: int,
    events: dict | None = None,
    chunk_k: int = DEFAULT_CHUNK_K,
) -> tuple[int, int, dict]:
    """Compute inclusive [q_start, q_end] critical window for a rejected trajectory.

    Exact rules:
      - pre_approach_collision: [max(0, q_col - 3), q_col]
      - far_x_undershoot / placement_error: [q_transfer, q_release]
      - transfer_failure: [max(0, q_rc - 3), q_rc + 1]
      - grasp_failure: [0, min(7, q_fail + 1)]
    """
    require(num_rejected_queries > 0, "num_rejected_queries must be positive")
    max_q = num_rejected_queries - 1
    cls = str(rec.get("outcome_class", "unknown"))
    ev = events or {}
    ms = rec.get("milestones") or {}

    if cls == "pre_approach_collision":
        col_act = ev.get("pre_approach_collision_action", rec.get("pre_approach_collision_action"))
        require(col_act is not None, f"missing pre_approach_collision_action for {rec.get('rollout_id')}")
        q_col = int(col_act) // chunk_k
        q_start = max(0, q_col - 3)
        q_end = min(max_q, q_col)
        anchor = dict(q_col=q_col, col_act=int(col_act))
    elif cls in ("far_x_undershoot", "placement_error"):
        xfer_act = ev.get("transfer_confirmed_action", ms.get("transfer_confirmed_action"))
        rel_act = ev.get("release_action")
        require(xfer_act is not None, f"missing transfer_confirmed_action for {rec.get('rollout_id')}")
        q_transfer = int(xfer_act) // chunk_k
        if rel_act is not None:
            q_release = int(rel_act) // chunk_k
        else:
            q_release = min(max_q, q_transfer + 6)
        q_start = max(0, min(max_q, q_transfer))
        q_end = max(q_start, min(max_q, q_release))
        anchor = dict(
            q_transfer=q_transfer,
            xfer_act=int(xfer_act),
            q_release=q_release,
            rel_act=None if rel_act is None else int(rel_act),
        )
    elif cls == "transfer_failure":
        rc_act = ev.get("right_close_start_action", ms.get("right_close_start_action"))
        if rc_act is not None:
            q_rc = int(rc_act) // chunk_k
        else:
            lg_act = ev.get("left_grasp_action", ms.get("left_grasp_action"))
            q_rc = (int(lg_act) // chunk_k + 6) if lg_act is not None else 11
        q_start = max(0, q_rc - 3)
        q_end = min(max_q, q_rc + 1)
        anchor = dict(q_rc=q_rc, rc_act=None if rc_act is None else int(rc_act))
    elif cls == "grasp_failure":
        fail_act = ev.get("first_left_close_action")
        q_fail = (int(fail_act) // chunk_k) if fail_act is not None else 6
        q_start = 0
        q_end = min(max_q, min(7, q_fail + 1))
        anchor = dict(q_fail=q_fail, first_left_close_action=None if fail_act is None else int(fail_act))
    else:
        q_start = 0
        q_end = min(max_q, 19)
        anchor = dict(fallback=True)

    require(0 <= q_start <= q_end <= max_q, f"invalid window [{q_start}, {q_end}] for max_q={max_q}")
    return q_start, q_end, anchor


def build_dpo_window_pairs(
    *,
    m2_root: str | Path,
    m1_root: str | Path,
    subset_path: str | Path = DEFAULT_SUBSET,
    chunk_k: int = DEFAULT_CHUNK_K,
    output_manifest: str | Path | None = None,
) -> dict:
    """Build M3-B event-truncated critical-window Flow-DPO query pairs from true-success pairs only.

    Strictly requires:
      - seed in RL_TRAIN (zero RL_VAL / H leakage)
      - chosen.native_success == True AND rejected.native_success == False (all failure_over_failure excluded)
    """
    verify_hard_subset(subset_path)
    subset = read(subset_path)
    allowed_train = set(subset["splits"]["RL_TRAIN"])

    m2_root = Path(m2_root)
    m1_root = Path(m1_root)
    all_pairs = _load_jsonl(m2_root / "preference_pairs.jsonl")
    m2_records = _load_jsonl(m2_root / "m2_records.jsonl")
    rec_by_id = {str(r["rollout_id"]): r for r in m2_records}

    # Cache per-rollout query file lists and extracted failure events.
    npz_cache: dict[str, list[Path]] = {}
    event_cache: dict[str, dict] = {}
    window_cache: dict[str, tuple[int, int, dict]] = {}

    def get_npz_list(rid: str) -> list[Path]:
        if rid not in npz_cache:
            native_dir = _resolve_episode_native_dir(rec_by_id[rid], m1_root=m1_root, m2_root=m2_root)
            files = sorted((native_dir / "predictions").glob("query-*.npz"))
            require(len(files) > 0, f"No query-*.npz for {rid} in {native_dir}")
            npz_cache[rid] = files
        return npz_cache[rid]

    def get_rej_window(rid: str) -> tuple[int, int, dict]:
        if rid not in window_cache:
            rec = rec_by_id[rid]
            native_dir = _resolve_episode_native_dir(rec, m1_root=m1_root, m2_root=m2_root)
            ev = extract_failure_event_actions(rec, native_dir)
            event_cache[rid] = ev
            n_rej = len(get_npz_list(rid))
            window_cache[rid] = compute_critical_query_window(
                rec, num_rejected_queries=n_rej, events=ev, chunk_k=chunk_k
            )
        return window_cache[rid]

    episode_pairs_used = []
    excluded_failure_over_failure = 0
    aligned_query_pairs = []
    mode_stats = defaultdict(
        lambda: dict(
            episode_pairs=0,
            unique_rejected=set(),
            window_starts=[],
            window_ends=[],
            kept_queries=0,
            total_rejected_queries=0,
            tail_dropped_queries=0,
            prefix_dropped_queries=0,
        )
    )

    for p in all_pairs:
        seed = int(p["seed"])
        require(seed in allowed_train, f"DPO leakage guard: seed {seed} outside RL_TRAIN")
        c_ok = bool(p["chosen"]["native_success"])
        r_ok = bool(p["rejected"]["native_success"])
        if not c_ok or r_ok:
            if not c_ok and not r_ok:
                excluded_failure_over_failure += 1
            continue

        cid = str(p["chosen"]["rollout_id"])
        rid = str(p["rejected"]["rollout_id"])
        c_files = get_npz_list(cid)
        r_files = get_npz_list(rid)
        q_start, q_end, anchor = get_rej_window(rid)

        rej_cls = str(p["rejected"]["outcome_class"])
        st = mode_stats[rej_cls]
        st["episode_pairs"] += 1
        st["unique_rejected"].add(rid)
        st["window_starts"].append(q_start)
        st["window_ends"].append(q_end)
        st["total_rejected_queries"] += len(r_files)
        st["prefix_dropped_queries"] += q_start
        st["tail_dropped_queries"] += (len(r_files) - 1 - q_end)

        n_aligned = 0
        for q_rej in range(q_start, q_end + 1):
            q_chosen = min(q_rej, len(c_files) - 1)
            aligned_query_pairs.append(
                dict(
                    seed=seed,
                    pair_type=p["pair_type"],
                    rejected_outcome=rej_cls,
                    reward_margin=float(p["reward_margin"]),
                    chosen_rollout_id=cid,
                    rejected_rollout_id=rid,
                    chosen_query_index=q_chosen,
                    rejected_query_index=q_rej,
                    chosen_npz=str(c_files[q_chosen]),
                    rejected_npz=str(r_files[q_rej]),
                    window=[q_start, q_end],
                )
            )
            n_aligned += 1
        st["kept_queries"] += n_aligned

        episode_pairs_used.append(
            dict(
                seed=seed,
                pair_type=p["pair_type"],
                rejected_outcome=rej_cls,
                reward_margin=float(p["reward_margin"]),
                chosen_rollout_id=cid,
                rejected_rollout_id=rid,
                chosen_num_queries=len(c_files),
                rejected_num_queries=len(r_files),
                window=[q_start, q_end],
                aligned_queries=n_aligned,
                tail_dropped_queries=len(r_files) - 1 - q_end,
                anchor=anchor,
            )
        )

    by_failure_mode = {}
    for cls, st in sorted(mode_stats.items()):
        tot_r = st["total_rejected_queries"]
        tail_d = st["tail_dropped_queries"]
        kept = st["kept_queries"]
        by_failure_mode[cls] = dict(
            episode_pairs=st["episode_pairs"],
            unique_rejected=len(st["unique_rejected"]),
            window_start_min=min(st["window_starts"]),
            window_start_max=max(st["window_starts"]),
            window_end_min=min(st["window_ends"]),
            window_end_max=max(st["window_ends"]),
            kept_aligned_queries=kept,
            total_rejected_queries=tot_r,
            prefix_dropped_queries=st["prefix_dropped_queries"],
            tail_dropped_queries=tail_d,
            tail_drop_ratio=round(tail_d / tot_r, 4) if tot_r else 0.0,
            total_drop_ratio=round((tot_r - kept) / tot_r, 4) if tot_r else 0.0,
        )

    tot_rej_q = sum(x["rejected_num_queries"] for x in episode_pairs_used)
    tot_tail_d = sum(x["tail_dropped_queries"] for x in episode_pairs_used)
    manifest = dict(
        stage="M3B_FLOW_DPO_WINDOW_PAIRS",
        subset_sha256=subset["manifest_sha256"],
        chunk_k=int(chunk_k),
        episode_pairs_total=len(episode_pairs_used),
        excluded_failure_over_failure=excluded_failure_over_failure,
        aligned_query_pairs_total=len(aligned_query_pairs),
        total_rejected_queries=tot_rej_q,
        total_tail_dropped_queries=tot_tail_d,
        overall_tail_drop_ratio=round(tot_tail_d / tot_rej_q, 4) if tot_rej_q else 0.0,
        overall_total_drop_ratio=round((tot_rej_q - len(aligned_query_pairs)) / tot_rej_q, 4)
        if tot_rej_q
        else 0.0,
        by_failure_mode=by_failure_mode,
        episode_pairs=episode_pairs_used,
        query_pairs=aligned_query_pairs,
    )
    manifest["manifest_sha256"] = digest(manifest)
    if output_manifest is not None:
        _atomic_save(output_manifest, manifest)
    return manifest

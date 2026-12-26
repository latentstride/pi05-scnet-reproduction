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
DEFAULT_DPO_NN_ALIGN_RADIUS = 3
DEFAULT_DPO_MAX_ARM12_DIFF = 0.35
DEFAULT_DPO_COLLISION_WEIGHT = 0.5
DEFAULT_DPO_WEIGHTING_MODE = "inv_freq_ep"
RGB_MARKER = b"XPL-RGB1"
SIX_PHASES = (
    "approach",
    "left_close",
    "lift",
    "right_approach",
    "handover_dual_grip_and_release",
    "right_place",
)


def _atomic_save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    save(tmp, obj)
    tmp.replace(path)


def _insert_rgb_marker(jpeg_bytes: bytes) -> bytes:
    """Stamp a JPEG COM segment with b'XPL-RGB1' right after JFIF APP0 (matching decode_image_bit.py)."""
    seg_len = len(RGB_MARKER) + 2
    segment = b"\xff\xfe" + seg_len.to_bytes(2, "big") + RGB_MARKER
    offset = 2
    if len(jpeg_bytes) >= 6 and jpeg_bytes[2:4] == b"\xff\xe0":
        app0_end = 4 + int.from_bytes(jpeg_bytes[4:6], "big")
        if app0_end <= len(jpeg_bytes):
            offset = app0_end
    return jpeg_bytes[:offset] + segment + jpeg_bytes[offset:]


def encode_rgb_jpeg(rgb: np.ndarray, *, quality: int = 95) -> bytes:
    """Encode an HWC uint8 RGB frame into a standard RGB JPEG stamped with COM='XPL-RGB1'."""
    arr = np.asarray(rgb)
    require(
        arr.ndim == 3 and arr.shape == (240, 320, 3) and arr.dtype == np.uint8,
        f"Expected (240, 320, 3) uint8 RGB image, got shape={arr.shape} dtype={arr.dtype}",
    )
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=int(quality))
    return _insert_rgb_marker(buf.getvalue())


def _extract_encoded_bytes(raw) -> bytes | None:
    """Normalize an HDF5/bytes image buffer to stripped bytes, or None if already a decoded 3D array."""
    if isinstance(raw, np.ndarray):
        if raw.ndim == 3 and raw.shape == (240, 320, 3) and raw.dtype == np.uint8:
            return None
        if raw.dtype.kind in {"S", "U"}:
            item = raw.item() if raw.ndim == 0 else raw.tobytes()
            b = item.encode("utf-8") if isinstance(item, str) else bytes(item)
            return b.rstrip(b"\x00")
        if raw.ndim == 1 and raw.dtype == np.uint8:
            return raw.tobytes().rstrip(b"\x00")
        return None
    if isinstance(raw, (bytes, bytearray, memoryview, np.bytes_)):
        return bytes(raw).rstrip(b"\x00")
    return None


def _decode_rgb_frame(raw) -> np.ndarray:
    """Decode either raw (240, 320, 3) uint8 RGB array or JPEG bytes into true uint8 RGB.

    Strictly matches runtime/scripts/step5_arx/data.py:decode_rgb:
      - Standard XPolicyLab JPEGs carry JPEG COM comment == b'XPL-RGB1' -> keep RGB order.
      - Legacy RoboTwin cv2.imencode JPEGs lack that marker (stored BGR-swapped) -> swap R/B back.
    """
    if isinstance(raw, np.ndarray) and raw.ndim == 3 and raw.shape == (240, 320, 3) and raw.dtype == np.uint8:
        return raw
    raw_bytes = _extract_encoded_bytes(raw)
    if raw_bytes is None:
        arr = np.asarray(raw)
        if arr.ndim == 3 and arr.shape == (240, 320, 3):
            return arr.astype(np.uint8, copy=False)
        raise ValueError(f"Unsupported RGB frame representation: shape={arr.shape}, dtype={arr.dtype}")
    from PIL import Image

    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        if img.format == "JPEG" and img.info.get("comment") != RGB_MARKER:
            rgb = rgb[..., ::-1].copy()
    require(rgb.shape == (240, 320, 3), f"Unexpected decoded RGB shape {rgb.shape}")
    return rgb


def check_handover_rgb_colors(rgb: np.ndarray, *, min_pixels: int = 40) -> dict:
    """Position-invariant red-block / blue-target RGB channel verification on a decoded head_camera frame."""
    arr = np.asarray(rgb, dtype=np.uint8)
    require(arr.ndim == 3 and arr.shape == (240, 320, 3), f"bad RGB frame shape {arr.shape}")
    r = arr[..., 0].astype(np.int32)
    g = arr[..., 1].astype(np.int32)
    b = arr[..., 2].astype(np.int32)
    red_mask = (r >= 150) & (g <= 70) & (b <= 70) & ((r - b) >= 100)
    blue_mask = (b >= 150) & (r <= 70) & (g <= 70) & ((b - r) >= 100)
    red_px = int(red_mask.sum())
    blue_px = int(blue_mask.sum())
    red_mean = [round(float(x), 2) for x in arr[red_mask].mean(axis=0)] if red_px > 0 else None
    blue_mean = [round(float(x), 2) for x in arr[blue_mask].mean(axis=0)] if blue_px > 0 else None
    passed = bool(
        red_px >= min_pixels
        and blue_px >= min_pixels
        and red_mean is not None
        and blue_mean is not None
        and red_mean[0] > 170.0
        and red_mean[2] < 60.0
        and blue_mean[2] > 170.0
        and blue_mean[0] < 60.0
    )
    return dict(
        passed=passed,
        red_pixels=red_px,
        blue_pixels=blue_px,
        red_mean_rgb=red_mean,
        blue_mean_rgb=blue_mean,
    )


def inspect_h5_rgb_encoding(
    h5_or_reader,
    *,
    max_episodes: int = 10,
    camera: str = "head_camera",
    min_pixels: int = 40,
) -> dict:
    """Audit XPL-RGB1 marker ratio and decoded red-block/blue-pad color sanity on an H5 dataset."""
    from PIL import Image

    close_after = False
    if isinstance(h5_or_reader, (str, Path)):
        reader = Clean150TrainReader(h5_or_reader)
        close_after = True
    else:
        reader = h5_or_reader

    try:
        ep_ids = sorted(reader.episodes.keys(), key=str)[: max(1, int(max_episodes))]
        raw_array_n = 0
        marked_n = 0
        legacy_n = 0
        other_fmt_n = 0
        color_pass_n = 0
        color_samples = []
        for ep_id in ep_ids:
            grp = reader.episodes[ep_id]
            raw = _resolve_camera_dataset(grp, camera)[0]
            raw_bytes = _extract_encoded_bytes(raw)
            if raw_bytes is None:
                raw_array_n += 1
            else:
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    if img.format == "JPEG":
                        if img.info.get("comment") == RGB_MARKER:
                            marked_n += 1
                        else:
                            legacy_n += 1
                    else:
                        other_fmt_n += 1
            rgb = _decode_rgb_frame(raw)
            cc = check_handover_rgb_colors(rgb, min_pixels=min_pixels)
            if cc["passed"]:
                color_pass_n += 1
            color_samples.append(dict(episode=ep_id, **cc))

        jpeg_total = marked_n + legacy_n
        return dict(
            h5_path=str(reader.h5_path),
            camera=camera,
            sampled_episodes=len(ep_ids),
            raw_array_count=raw_array_n,
            jpeg_marked_xpl_rgb1_count=marked_n,
            jpeg_legacy_unmarked_count=legacy_n,
            other_format_count=other_fmt_n,
            xpl_rgb1_ratio=(round(marked_n / jpeg_total, 4) if jpeg_total > 0 else None),
            legacy_bgr_corrected_ratio=(round(legacy_n / jpeg_total, 4) if jpeg_total > 0 else None),
            color_check_passed_count=color_pass_n,
            color_check_all_passed=(color_pass_n == len(ep_ids) and len(ep_ids) > 0),
            sample_diagnostics=color_samples[:3],
        )
    finally:
        if close_after:
            reader.close()


def extract_six_phase_events(targets: np.ndarray) -> dict[str, int]:
    """Extract the 7 handover_block expert phase event indices from (T, 14) drive_target.

    Exact self-contained equivalent of runtime/scripts/step5_arx/sampling.py:grasp_events +
    experiments/final_clean150_ema/sampling_six.py:events.
    """
    q = np.asarray(targets, dtype=np.float64)
    require(q.ndim == 2 and q.shape[1] == ACTION_DIM_ACTIVE and len(q) >= 10, f"bad drive_target shape {q.shape}")
    left_grip = q[:, 6]
    starts = np.flatnonzero(np.diff(left_grip) < -1e-4) + 1
    require(starts.size > 0, "Expert episode has no left gripper closure")
    close = int(starts[0])
    closed_rel = np.flatnonzero(left_grip[close:] <= 1e-4)
    require(closed_rel.size > 0, "Expert left gripper does not complete closure")
    left_closed = close + int(closed_rel[0])
    moving_rel = np.flatnonzero(np.max(np.abs(np.diff(q[left_closed:, :6], axis=0)), axis=1) > 1e-4)
    require(moving_rel.size > 0, "Expert episode has no left arm movement after closure")
    lift = left_closed + 1 + int(moving_rel[0])

    def _first(cond: np.ndarray, start: int, name: str) -> int:
        idx = np.flatnonzero(cond & (np.arange(len(cond)) >= start))
        require(idx.size > 0, f"Missing expert event {name}")
        return int(idx[0])

    right_delta = np.r_[0.0, np.diff(q[:, 13])]
    right_close = _first(right_delta < -1e-4, left_closed, "right_close")
    right_closed = _first(q[:, 13] <= 1e-4, right_close, "right_closed")
    left_delta = np.r_[0.0, np.diff(q[:, 6])]
    left_release = _first(left_delta > 1e-4, right_closed, "left_release_after_right_closed")
    right_release = _first(right_delta > 1e-4, left_release, "right_release_at_place")
    return dict(
        left_close=close,
        lift=lift,
        left_closed=left_closed,
        right_close=right_close,
        right_closed=right_closed,
        left_release=left_release,
        right_release=right_release,
    )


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
        events_manifest_path: str | Path | None = None,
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

        # Optional external events mapping (e.g. research/final_20261126/collection-manifest.json)
        self._external_events: dict = {}
        if events_manifest_path is None:
            default_manifest = FINAL / "collection-manifest.json"
            if default_manifest.is_file():
                events_manifest_path = default_manifest
        if events_manifest_path is not None and Path(events_manifest_path).is_file():
            em = read(events_manifest_path)
            if isinstance(em, dict) and isinstance(em.get("accepted"), list):
                for item in em["accepted"]:
                    if isinstance(item, dict) and "events" in item:
                        if "train_episode" in item:
                            self._external_events[int(item["train_episode"])] = dict(item["events"])
                        if "episode_id" in item:
                            self._external_events[item["episode_id"]] = dict(item["events"])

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

    def episode_events(self, ep_id, *, verify_against_drive: bool = True) -> dict[str, int]:
        """Return 6-phase event indices for an episode (from H5 attrs, collection-manifest, or drive_target)."""
        grp = self.episodes[ep_id]
        stored = None
        if "events" in grp.attrs:
            raw = grp.attrs["events"]
            stored = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
        elif ep_id in self._external_events:
            # Only trust collection-manifest.json if episode seed (if present) or frame count matches
            cand = self._external_events[ep_id]
            if int(grp["drive_target"].shape[0]) > int(cand.get("right_release", -1)):
                stored = cand

        computed = extract_six_phase_events(grp["drive_target"][:])
        if stored is not None and verify_against_drive:
            # Verify stored metadata matches drive_target if keys match
            keys = ("left_close", "lift", "left_closed", "right_close", "right_closed", "left_release", "right_release")
            if all(k in stored for k in keys):
                # If stored came from H5 attrs (Hard-Tail H5), require exact agreement
                if "events" in grp.attrs:
                    for k in keys:
                        require(
                            int(stored[k]) == int(computed[k]),
                            f"Episode {ep_id} H5 attrs event mismatch on {k}: {stored[k]} != {computed[k]}",
                        )
        return computed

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


class SixPhaseH5Sampler:
    """Clean150 native SixPhaseSampler ported to Clean150TrainReader (works for clean150 & Hard-Tail H5).

    Exact rule matching experiments/final_clean150_ema/sampling_six.py:
      - 80% uniform terminal windows (micro_index % 5 != 0)
      - Every 5th microbatch (micro_index % 5 == 0): round-robin across SIX_PHASES,
        episode-uniform draw (1 random frame inside that phase's window per drawn episode).
    """

    def __init__(self, reader: Clean150TrainReader):
        self.reader = reader
        self.terminal_windows = tuple(reader.indices())
        self.phases: dict[str, list[tuple]] = {name: [] for name in SIX_PHASES}
        self.episode_pools: dict[str, dict] = {name: {} for name in SIX_PHASES}
        self.events: dict = {}

        for ep_id in sorted(reader.episodes.keys(), key=str):
            n_frames = int(reader.episodes[ep_id]["drive_target"].shape[0])
            ev = reader.episode_events(ep_id)
            self.events[str(ep_id)] = ev
            close, lift, rc, lr, rr = (
                ev["left_close"],
                ev["lift"],
                ev["right_close"],
                ev["left_release"],
                ev["right_release"],
            )
            ranges = (
                range(close - 8, close - 4),
                range(close - 4, close),
                range(lift - 4, lift),
                range(rc - 8, rc - 4),
                list(range(rc - 4, rc)) + list(range(lr - 4, lr)),
                range(lr, rr + 4),
            )
            for phase, idxs in zip(SIX_PHASES, ranges, strict=True):
                pool = sorted({(ep_id, int(t)) for t in idxs if 0 <= int(t) < n_frames - 1})
                require(len(pool) > 0, f"Empty SixPhase pool ep={ep_id} phase={phase} events={ev}")
                self.episode_pools[phase][ep_id] = pool
                self.phases[phase].extend(pool)

    def sample_indices(self, seed: int, micro_index: int, size: int) -> list[tuple]:
        size = int(size)
        require(size >= 1, "batch size must be >= 1")
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(micro_index)]))
        if int(micro_index) % 5 != 0:
            replace = len(self.terminal_windows) < size
            chosen = rng.choice(len(self.terminal_windows), size=size, replace=replace)
            return [self.terminal_windows[int(i)] for i in chosen]
        phase = SIX_PHASES[(int(micro_index) // 5 - 1) % len(SIX_PHASES)]
        eps = sorted(self.episode_pools[phase].keys(), key=str)
        replace = len(eps) < size
        selected_idx = rng.choice(len(eps), size=size, replace=replace)
        out = []
        for idx in selected_idx:
            ep = eps[int(idx)]
            pool = self.episode_pools[phase][ep]
            out.append(pool[int(rng.integers(len(pool)))])
        return out

    def sample_batch(self, seed: int, micro_index: int, size: int) -> list[dict]:
        return [self.reader.read(ep, t, terminal=True) for ep, t in self.sample_indices(seed, micro_index, size)]

    def manifest(self) -> dict:
        return dict(
            episodes=len(self.events),
            terminal_windows=len(self.terminal_windows),
            phases={
                k: dict(windows=len(v), episodes=len(self.episode_pools[k]))
                for k, v in self.phases.items()
            },
            rule=(
                "80% uniform terminal windows; every fifth microbatch round-robin six phases, "
                "episode-uniform; original targets unchanged"
            ),
            windows=(
                "approach left_close-8:-4; left_close left_close-4:0; lift lift-4:0; "
                "right_approach right_close-8:-4; handover union right_close-4:0 and left_release-4:0; "
                "right_place left_release:right_release+4"
            ),
        )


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


def _load_state_only_from_npz(path: str | Path) -> np.ndarray:
    """Read only the 14D state vector from a query-*.npz file for fast alignment/filtering."""
    with np.load(path) as data:
        state = np.asarray(data["state"], dtype=np.float64)
    require(state.shape == (ACTION_DIM_ACTIVE,) and bool(np.isfinite(state).all()), f"bad state14 in {path}")
    return state


def _summary_stats_float(vals: list[float]) -> dict:
    if not vals:
        return dict(n=0, min=None, median=None, mean=None, p90=None, max=None)
    arr = np.asarray(vals, dtype=np.float64)
    return dict(
        n=int(arr.size),
        min=round(float(np.min(arr)), 4),
        median=round(float(np.median(arr)), 4),
        mean=round(float(np.mean(arr)), 4),
        p90=round(float(np.percentile(arr, 90)), 4),
        max=round(float(np.max(arr)), 4),
    )


def build_dpo_window_pairs(
    *,
    m2_root: str | Path,
    m1_root: str | Path,
    subset_path: str | Path = DEFAULT_SUBSET,
    chunk_k: int = DEFAULT_CHUNK_K,
    nn_align_radius: int = DEFAULT_DPO_NN_ALIGN_RADIUS,
    max_arm12_diff: float | None = DEFAULT_DPO_MAX_ARM12_DIFF,
    collision_weight: float = DEFAULT_DPO_COLLISION_WEIGHT,
    weighting_mode: str = DEFAULT_DPO_WEIGHTING_MODE,
    output_manifest: str | Path | None = None,
) -> dict:
    """Build M3-B event-truncated critical-window Flow-DPO query pairs from true-success pairs only.

    Strictly requires:
      - seed in RL_TRAIN (zero RL_VAL / H leakage)
      - chosen.native_success == True AND rejected.native_success == False (all failure_over_failure excluded)

    Round 2 cleaning & weighting (enabled by default; backward-compatible via explicit args):
      - Local nearest-neighbor state realignment in `[max(0, q_l - r), min(len_w - 1, q_l + r)]`
        minimizing 12D arm-joint L2 distance `||state_w - state_l||_2` (ties prefer minimal `|q_w - q_l|`).
      - Hard arm12 state-divergence gate (`arm12_diff <= max_arm12_diff`, default `0.35 rad`).
      - Sample weighting via `inv_freq_ep` (`1 / episode_pairs_of_chosen * class_weight`, with
        `pre_approach_collision = collision_weight` and all other classes `1.0`), normalized to sum to 1.0.
    """
    require(type(nn_align_radius) is int and nn_align_radius >= 0, "nn_align_radius must be non-negative int")
    if max_arm12_diff is not None:
        max_arm12_diff = float(max_arm12_diff)
        require(math.isfinite(max_arm12_diff) and max_arm12_diff > 0.0, "max_arm12_diff must be positive or None")
    collision_weight = float(collision_weight)
    require(math.isfinite(collision_weight) and collision_weight > 0.0, "collision_weight must be positive")
    require(weighting_mode in ("inv_freq_ep", "uniform"), f"unsupported weighting_mode: {weighting_mode}")

    verify_hard_subset(subset_path)
    subset = read(subset_path)
    allowed_train = set(subset["splits"]["RL_TRAIN"])

    m2_root = Path(m2_root)
    m1_root = Path(m1_root)
    all_pairs = _load_jsonl(m2_root / "preference_pairs.jsonl")
    m2_records = _load_jsonl(m2_root / "m2_records.jsonl")
    rec_by_id = {str(r["rollout_id"]): r for r in m2_records}

    # Cache per-rollout query file lists, 14D states, and extracted failure events.
    npz_cache: dict[str, list[Path]] = {}
    state_cache: dict[Path, np.ndarray] = {}
    event_cache: dict[str, dict] = {}
    window_cache: dict[str, tuple[int, int, dict]] = {}

    def get_npz_list(rid: str) -> list[Path]:
        if rid not in npz_cache:
            native_dir = _resolve_episode_native_dir(rec_by_id[rid], m1_root=m1_root, m2_root=m2_root)
            files = sorted((native_dir / "predictions").glob("query-*.npz"))
            require(len(files) > 0, f"No query-*.npz for {rid} in {native_dir}")
            npz_cache[rid] = files
        return npz_cache[rid]

    def get_state14(npz_path: Path) -> np.ndarray:
        if npz_path not in state_cache:
            state_cache[npz_path] = _load_state_only_from_npz(npz_path)
        return state_cache[npz_path]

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

    episode_pairs_before_filter = []
    episode_pairs_used = []
    excluded_failure_over_failure = 0
    aligned_query_pairs_before = []
    aligned_query_pairs = []
    mode_stats = defaultdict(
        lambda: dict(
            episode_pairs_before=0,
            episode_pairs=0,
            unique_rejected=set(),
            window_starts=[],
            window_ends=[],
            queries_before_filter=0,
            kept_queries=0,
            filtered_out_queries=0,
            total_rejected_queries=0,
            tail_dropped_queries=0,
            prefix_dropped_queries=0,
            orig_arm12_diffs=[],
            realigned_arm12_diffs=[],
            kept_arm12_diffs=[],
            release_end_total=0,
            release_end_kept=0,
            release_end_kept_diffs=[],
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
        st["episode_pairs_before"] += 1
        st["unique_rejected"].add(rid)
        st["window_starts"].append(q_start)
        st["window_ends"].append(q_end)
        st["total_rejected_queries"] += len(r_files)
        st["prefix_dropped_queries"] += q_start
        st["tail_dropped_queries"] += (len(r_files) - 1 - q_end)

        n_before = 0
        n_kept = 0
        len_w = len(c_files)
        for q_rej in range(q_start, q_end + 1):
            st_rej = get_state14(r_files[q_rej])
            q_orig = min(q_rej, len_w - 1)
            orig_diff_vec = get_state14(c_files[q_orig]) - st_rej
            orig_arm12 = float(np.linalg.norm(orig_diff_vec[ARM_INDICES]))

            lo = max(0, q_rej - nn_align_radius)
            hi = min(len_w - 1, q_rej + nn_align_radius)
            best_key = None
            best_q = q_orig
            best_arm12 = orig_arm12
            best_grip2 = float(np.linalg.norm(orig_diff_vec[GRIPPER_INDICES]))
            for cand_q in range(lo, hi + 1):
                diff_vec = get_state14(c_files[cand_q]) - st_rej
                arm12 = float(np.linalg.norm(diff_vec[ARM_INDICES]))
                # Deterministic tie-breaking: smallest distance -> smallest |q_w - q_l| -> smallest q_w
                cand_key = (round(arm12, 12), abs(cand_q - q_rej), cand_q)
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_q = cand_q
                    best_arm12 = arm12
                    best_grip2 = float(np.linalg.norm(diff_vec[GRIPPER_INDICES]))

            dist_from_end = int(q_end - q_rej)
            is_release_end = (rej_cls == "far_x_undershoot" and dist_from_end <= 1) or (
                rej_cls == "placement_error" and dist_from_end <= 2
            )
            if is_release_end:
                st["release_end_total"] += 1

            st["orig_arm12_diffs"].append(orig_arm12)
            st["realigned_arm12_diffs"].append(best_arm12)
            n_before += 1

            q_entry = dict(
                seed=seed,
                pair_type=p["pair_type"],
                rejected_outcome=rej_cls,
                reward_margin=float(p["reward_margin"]),
                chosen_rollout_id=cid,
                rejected_rollout_id=rid,
                chosen_query_index=best_q,
                orig_chosen_query_index=q_orig,
                rejected_query_index=q_rej,
                align_shift=int(best_q - q_rej),
                orig_arm12_diff=round(orig_arm12, 6),
                arm12_diff=round(best_arm12, 6),
                grip2_diff=round(best_grip2, 6),
                dist_from_window_end=dist_from_end,
                chosen_npz=str(c_files[best_q]),
                rejected_npz=str(r_files[q_rej]),
                window=[q_start, q_end],
            )
            aligned_query_pairs_before.append(q_entry)

            keep = max_arm12_diff is None or best_arm12 <= max_arm12_diff
            if keep:
                aligned_query_pairs.append(q_entry)
                st["kept_arm12_diffs"].append(best_arm12)
                if is_release_end:
                    st["release_end_kept"] += 1
                    st["release_end_kept_diffs"].append(best_arm12)
                n_kept += 1

        st["queries_before_filter"] += n_before
        st["kept_queries"] += n_kept
        st["filtered_out_queries"] += (n_before - n_kept)

        ep_rec = dict(
            seed=seed,
            pair_type=p["pair_type"],
            rejected_outcome=rej_cls,
            reward_margin=float(p["reward_margin"]),
            chosen_rollout_id=cid,
            rejected_rollout_id=rid,
            chosen_num_queries=len(c_files),
            rejected_num_queries=len(r_files),
            window=[q_start, q_end],
            aligned_queries_before_filter=n_before,
            aligned_queries=n_kept,
            filtered_out_queries=n_before - n_kept,
            tail_dropped_queries=len(r_files) - 1 - q_end,
            anchor=anchor,
        )
        episode_pairs_before_filter.append(ep_rec)
        if n_kept > 0:
            st["episode_pairs"] += 1
            episode_pairs_used.append(ep_rec)

    require(len(aligned_query_pairs) > 0, "All DPO aligned query pairs were filtered out by max_arm12_diff")

    # Compute normalized per-query sample weights (InvFreq-Ep * class_weight).
    ep_count_by_chosen = Counter(ep["chosen_rollout_id"] for ep in episode_pairs_used)
    raw_weights = []
    for q_entry in aligned_query_pairs:
        cid = q_entry["chosen_rollout_id"]
        cls = q_entry["rejected_outcome"]
        if weighting_mode == "inv_freq_ep":
            inv_freq = 1.0 / float(ep_count_by_chosen[cid])
            cls_w = collision_weight if cls == "pre_approach_collision" else 1.0
            rw = inv_freq * cls_w
        else:
            rw = 1.0
        q_entry["raw_weight"] = round(rw, 8)
        raw_weights.append(rw)

    total_raw_weight = float(sum(raw_weights))
    require(total_raw_weight > 0.0 and math.isfinite(total_raw_weight), "invalid DPO sample weight sum")
    for q_entry, rw in zip(aligned_query_pairs, raw_weights):
        q_entry["sample_weight"] = float(rw / total_raw_weight)

    effective_weight_by_failure_mode: dict[str, float] = {}
    chosen_weight_agg = defaultdict(lambda: dict(total_weight=0.0, kept_queries=0, by_mode=defaultdict(float)))
    for q_entry in aligned_query_pairs:
        cls = q_entry["rejected_outcome"]
        cid = q_entry["chosen_rollout_id"]
        w = q_entry["sample_weight"]
        effective_weight_by_failure_mode[cls] = effective_weight_by_failure_mode.get(cls, 0.0) + w
        chosen_weight_agg[cid]["total_weight"] += w
        chosen_weight_agg[cid]["kept_queries"] += 1
        chosen_weight_agg[cid]["by_mode"][cls] += w

    effective_weight_by_failure_mode = {
        k: round(v, 6) for k, v in sorted(effective_weight_by_failure_mode.items())
    }
    effective_weight_by_chosen_rollout = {}
    for cid in sorted(chosen_weight_agg.keys()):
        info = chosen_weight_agg[cid]
        effective_weight_by_chosen_rollout[cid] = dict(
            episode_pairs=int(ep_count_by_chosen[cid]),
            kept_queries=int(info["kept_queries"]),
            total_weight=round(float(info["total_weight"]), 6),
            by_failure_mode={m: round(float(wv), 6) for m, wv in sorted(info["by_mode"].items())},
        )

    by_failure_mode = {}
    release_end_retention = {}
    for cls, st in sorted(mode_stats.items()):
        tot_r = st["total_rejected_queries"]
        tail_d = st["tail_dropped_queries"]
        kept = st["kept_queries"]
        by_failure_mode[cls] = dict(
            episode_pairs_before_filter=st["episode_pairs_before"],
            episode_pairs=st["episode_pairs"],
            unique_rejected=len(st["unique_rejected"]),
            window_start_min=min(st["window_starts"]),
            window_start_max=max(st["window_starts"]),
            window_end_min=min(st["window_ends"]),
            window_end_max=max(st["window_ends"]),
            queries_before_filter=st["queries_before_filter"],
            kept_aligned_queries=kept,
            filtered_out_queries=st["filtered_out_queries"],
            total_rejected_queries=tot_r,
            prefix_dropped_queries=st["prefix_dropped_queries"],
            tail_dropped_queries=tail_d,
            tail_drop_ratio=round(tail_d / tot_r, 4) if tot_r else 0.0,
            total_drop_ratio=round((tot_r - kept) / tot_r, 4) if tot_r else 0.0,
            orig_arm12_diff=_summary_stats_float(st["orig_arm12_diffs"]),
            realigned_arm12_diff=_summary_stats_float(st["realigned_arm12_diffs"]),
            kept_arm12_diff=_summary_stats_float(st["kept_arm12_diffs"]),
            effective_weight_share=effective_weight_by_failure_mode.get(cls, 0.0),
        )
        if st["release_end_total"] > 0:
            release_end_retention[cls] = dict(
                kept=st["release_end_kept"],
                total=st["release_end_total"],
                retention_rate=round(st["release_end_kept"] / st["release_end_total"], 4),
                kept_arm12_max=round(max(st["release_end_kept_diffs"]), 4) if st["release_end_kept_diffs"] else None,
            )

    tot_rej_q = sum(x["rejected_num_queries"] for x in episode_pairs_before_filter)
    tot_tail_d = sum(x["tail_dropped_queries"] for x in episode_pairs_before_filter)
    manifest = dict(
        stage="M3B_FLOW_DPO_WINDOW_PAIRS",
        subset_sha256=subset["manifest_sha256"],
        chunk_k=int(chunk_k),
        nn_align_radius=int(nn_align_radius),
        max_arm12_diff=max_arm12_diff,
        collision_weight=collision_weight,
        weighting_mode=weighting_mode,
        episode_pairs_before_filter=len(episode_pairs_before_filter),
        episode_pairs_total=len(episode_pairs_used),
        excluded_failure_over_failure=excluded_failure_over_failure,
        aligned_query_pairs_before_filter=len(aligned_query_pairs_before),
        aligned_query_pairs_filtered_out=len(aligned_query_pairs_before) - len(aligned_query_pairs),
        aligned_query_pairs_total=len(aligned_query_pairs),
        total_rejected_queries=tot_rej_q,
        total_tail_dropped_queries=tot_tail_d,
        overall_tail_drop_ratio=round(tot_tail_d / tot_rej_q, 4) if tot_rej_q else 0.0,
        overall_total_drop_ratio=round((tot_rej_q - len(aligned_query_pairs)) / tot_rej_q, 4)
        if tot_rej_q
        else 0.0,
        release_end_retention=release_end_retention,
        effective_weight_by_failure_mode=effective_weight_by_failure_mode,
        effective_weight_by_chosen_rollout=effective_weight_by_chosen_rollout,
        by_failure_mode=by_failure_mode,
        episode_pairs=episode_pairs_used,
        query_pairs=aligned_query_pairs,
    )
    manifest["manifest_sha256"] = digest(manifest)
    if output_manifest is not None:
        _atomic_save(output_manifest, manifest)
    return manifest

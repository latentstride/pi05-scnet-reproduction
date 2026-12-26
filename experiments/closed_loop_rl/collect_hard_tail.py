"""Stage C1 native CuRobo 0.7.8 + Warp ARX-X5 Hard-Tail expert collector and Train-only H5 packer."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
import traceback

import h5py
import numpy as np

from experiments.closed_loop_rl.datasets import (
    ACTION_DIM_ACTIVE,
    CAMERAS,
    GRIPPER_INDICES,
    PROMPT,
    Clean150TrainReader,
    SixPhaseH5Sampler,
    _decode_rgb_frame,
    check_handover_rgb_colors,
    encode_rgb_jpeg,
    extract_six_phase_events,
    inspect_h5_rgb_encoding,
    load_norm_stats,
)
from experiments.closed_loop_rl.hard_seeds import DEFAULT_OUTPUT as DEFAULT_SUBSET
from experiments.closed_loop_rl.hard_tail_seeds import (
    DEFAULT_OUTPUT as DEFAULT_HARD_TAIL_SEEDS,
    EDGE_TARGET_N,
    FAR_BIN_QUOTAS,
    FAR_TARGET_N,
    TOTAL_TARGET_N,
    verify_hard_tail_seed_pool,
)
from experiments.transfer_events.common import ROOT, digest, read, require, save

SCHEMA = "robotwin-arx-x5-drive-target-v1"
DATASET_VARIANT = "hard-tail-60-expert-train-only-v1"
MIN_VALID_FRAMES = 180
MAX_VALID_FRAMES = 480
DEFAULT_SAVE_FREQ = 15
DEFAULT_JPEG_QUALITY = 95


def _atomic_save_json(path: Path, obj: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    save(tmp, obj)
    tmp.replace(path)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_arx_curobo_asset(pace_dir: str | Path, dest_asset_dir: str | Path) -> Path:
    """Create an isolated ARX-X5 asset copy with valid 6-DOF curobo.yml (original asset untouched).

    Replicates the audited clean150 setup (research/final_20261126/historical/expert-clean-probe.md):
      - Substitute `${ASSETS_PATH}` with absolute `pace_dir` path for URDF & collision spheres;
      - Align 7-item `retract_config`, `null_space_weight`, `cspace_distance_weight` arrays to 6 joints;
      - Keep URDF, collision spheres, self-collision ignore list, buffers and joint order bit-identical.
    """
    import yaml

    pace = Path(pace_dir).resolve()
    src_asset = pace / "assets/embodiments/ARX-X5"
    dst_asset = Path(dest_asset_dir).resolve()
    require(src_asset.is_dir(), f"Missing ARX-X5 asset dir: {src_asset}")
    if dst_asset.exists():
        shutil.rmtree(dst_asset)
    shutil.copytree(src_asset, dst_asset)

    tmp_yml_path = src_asset / "curobo_tmp.yml"
    require(tmp_yml_path.is_file(), f"Missing {tmp_yml_path}")
    raw_text = tmp_yml_path.read_text(encoding="utf-8").replace("${ASSETS_PATH}", str(pace))
    cfg = yaml.safe_load(raw_text)

    kin = cfg["robot_cfg"]["kinematics"]
    urdf_abs = Path(kin["urdf_path"]).resolve()
    spheres_abs = Path(kin["collision_spheres"]).resolve()
    require(urdf_abs.is_file(), f"Missing ARX-X5 URDF: {urdf_abs}")
    require(spheres_abs.is_file(), f"Missing ARX-X5 collision spheres: {spheres_abs}")
    kin["urdf_path"] = str(urdf_abs)
    kin["collision_spheres"] = str(spheres_abs)

    cspace = kin["cspace"]
    n_joints = len(cspace["joint_names"])
    require(n_joints == 6, f"Expected 6 ARX-X5 arm joints, got {n_joints}")
    for key in ("retract_config", "null_space_weight", "cspace_distance_weight"):
        vals = list(cspace[key])
        require(len(vals) >= n_joints, f"cspace.{key} shorter than {n_joints}")
        cspace[key] = vals[:n_joints]

    out_yml = dst_asset / "curobo.yml"
    tmp_out = dst_asset / "curobo.yml.tmp"
    tmp_out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    tmp_out.replace(out_yml)
    return dst_asset


def compute_quota_status(
    accepted: list[dict],
    *,
    smoke_only: bool = False,
    edge_target: int = EDGE_TARGET_N,
    far_bin_quotas: dict[str, int] | None = None,
) -> dict:
    """Compute remaining collection quotas for edge_pose and 4 far_placement bins."""
    if smoke_only:
        edge_tgt = 1
        far_tgt = 1
        edge_done = sum(1 for r in accepted if r["stratum"] == "edge_pose")
        far_done = sum(1 for r in accepted if r["stratum"] == "far_placement")
        return dict(
            smoke_only=True,
            edge_done=edge_done,
            edge_target=edge_tgt,
            far_done=far_done,
            far_target=far_tgt,
            far_bins_done={},
            far_bins_target={},
            total_done=edge_done + far_done,
            total_target=edge_tgt + far_tgt,
            complete=(edge_done >= edge_tgt and far_done >= far_tgt),
        )

    bin_quotas = dict(far_bin_quotas or FAR_BIN_QUOTAS)
    edge_done = sum(1 for r in accepted if r["stratum"] == "edge_pose")
    far_bins_done = {
        b: sum(1 for r in accepted if r["stratum"] == "far_placement" and r.get("far_bin") == b)
        for b in bin_quotas
    }
    far_done = sum(far_bins_done.values())
    far_tgt = sum(bin_quotas.values())
    complete = (edge_done >= edge_target) and all(far_bins_done[b] >= bin_quotas[b] for b in bin_quotas)
    return dict(
        smoke_only=False,
        edge_done=edge_done,
        edge_target=edge_target,
        far_done=far_done,
        far_target=far_tgt,
        far_bins_done=far_bins_done,
        far_bins_target=bin_quotas,
        total_done=edge_done + far_done,
        total_target=edge_target + far_tgt,
        complete=complete,
    )


def candidate_needed(cand: dict, quota_status: dict) -> bool:
    """Return True if accepting `cand` still helps satisfy an unfilled quota."""
    if quota_status["complete"]:
        return False
    if cand["stratum"] == "edge_pose":
        return quota_status["edge_done"] < quota_status["edge_target"]
    if cand["stratum"] == "far_placement":
        if quota_status["smoke_only"]:
            return quota_status["far_done"] < quota_status["far_target"]
        bn = cand["far_bin"]
        return quota_status["far_bins_done"].get(bn, 0) < quota_status["far_bins_target"].get(bn, 0)
    return False


def validate_and_write_episode_h5(
    ep_path: str | Path,
    *,
    seed: int,
    stratum: str,
    far_bin: str | None,
    drive_target: np.ndarray,
    rgb_jpegs: dict[str, list[bytes]],
    saved_ticks: list[int] | None = None,
    min_frames: int = MIN_VALID_FRAMES,
    max_frames: int = MAX_VALID_FRAMES,
    enforce_color_check: bool = True,
) -> dict:
    """Validate a single collected expert episode and write it atomically to HDF5."""
    q = np.asarray(drive_target, dtype=np.float32)
    require(
        q.ndim == 2 and q.shape[1] == ACTION_DIM_ACTIVE and bool(np.isfinite(q).all()),
        f"Invalid drive_target shape/finiteness: {q.shape}",
    )
    n_frames = int(q.shape[0])
    require(
        min_frames <= n_frames <= max_frames,
        f"Frame count {n_frames} outside valid range [{min_frames}, {max_frames}]",
    )
    g = q[:, GRIPPER_INDICES]
    require(bool(np.all((g >= -1e-4) & (g <= 1.0 + 1e-4))), "Gripper command out of [0, 1]")
    require(bool(np.all(g.min(axis=0) <= 0.05) and np.all(g.max(axis=0) >= 0.95)), "Gripper never toggled 0/1")

    events = extract_six_phase_events(q)
    for cam in CAMERAS:
        require(cam in rgb_jpegs and len(rgb_jpegs[cam]) == n_frames, f"Misaligned camera {cam}")

    # Decode frame 0 head_camera with standard reader & enforce red-block / blue-pad RGB channel check
    head0 = _decode_rgb_frame(rgb_jpegs["head_camera"][0])
    color_diag = check_handover_rgb_colors(head0)
    if enforce_color_check:
        require(color_diag["passed"], f"RGB color gate failed on seed {seed}: {color_diag}")

    ep_path = Path(ep_path)
    ep_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ep_path.with_suffix(".h5.tmp")
    with h5py.File(tmp_path, "w") as f:
        f.attrs["schema"] = SCHEMA
        f.attrs["prompt"] = PROMPT
        f.attrs["seed"] = int(seed)
        f.attrs["stratum"] = str(stratum)
        f.attrs["far_bin"] = "" if far_bin is None else str(far_bin)
        f.attrs["frames"] = int(n_frames)
        f.attrs["events"] = json.dumps(events, sort_keys=True)
        f.attrs["color_check"] = json.dumps(color_diag, sort_keys=True)
        f.create_dataset("drive_target", data=q, dtype=np.float32)
        if saved_ticks is not None:
            f.create_dataset("saved_ticks", data=np.asarray(saved_ticks, dtype=np.int64))
        for cam in CAMERAS:
            blobs = rgb_jpegs[cam]
            max_len = max(len(b) for b in blobs)
            f.create_dataset(cam, data=blobs, dtype=f"S{max_len}")
    tmp_path.replace(ep_path)

    return dict(
        seed=int(seed),
        stratum=str(stratum),
        far_bin=far_bin,
        frames=int(n_frames),
        events=events,
        color_check=color_diag,
        episode_h5=str(ep_path),
        sha256=_file_sha256(ep_path),
    )


def pack_hard_tail_h5(
    accepted_records: list[dict],
    output_h5: str | Path,
    *,
    norm_stats_path: str | Path | None = None,
    subset_path: str | Path = DEFAULT_SUBSET,
    dataset_variant: str = DATASET_VARIANT,
    verify_color_check: bool = True,
) -> dict:
    """Pack accepted per-episode HDF5s into a single Train-only H5 isomorphic to clean150."""
    require(len(accepted_records) > 0, "Cannot pack empty accepted_records")
    norm_stats = load_norm_stats(norm_stats_path)
    out_h5 = Path(output_h5)
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    tmp_h5 = out_h5.with_suffix(".h5.tmp")
    if tmp_h5.exists():
        tmp_h5.unlink()

    ordered = sorted(accepted_records, key=lambda r: (r["stratum"], r.get("far_bin") or "", int(r["seed"])))
    train_seeds = [int(r["seed"]) for r in ordered]
    require(len(set(train_seeds)) == len(train_seeds), "Duplicate seeds in accepted_records")

    manifest_entries = []
    with h5py.File(tmp_h5, "w") as dest:
        dest.attrs["schema"] = SCHEMA
        dest.attrs["dataset_variant"] = str(dataset_variant)
        dest.attrs["prompt"] = PROMPT
        dest.attrs["norm_stats"] = json.dumps(norm_stats, sort_keys=True)
        dest.attrs["train_seeds"] = json.dumps(train_seeds)
        train_grp = dest.create_group("train")

        for ep_idx, rec in enumerate(ordered):
            src_path = Path(rec["episode_h5"])
            require(src_path.is_file(), f"Missing episode H5: {src_path}")
            ep_grp = train_grp.create_group(str(ep_idx))
            with h5py.File(src_path, "r") as src:
                q = src["drive_target"][:].astype(np.float32)
                events = extract_six_phase_events(q)
                ep_grp.create_dataset("drive_target", data=q, dtype=np.float32)
                for cam in CAMERAS:
                    blobs = src[cam][:]
                    ep_grp.create_dataset(cam, data=blobs)
                ep_grp.attrs["seed"] = int(rec["seed"])
                ep_grp.attrs["stratum"] = str(rec["stratum"])
                ep_grp.attrs["far_bin"] = "" if rec.get("far_bin") is None else str(rec["far_bin"])
                ep_grp.attrs["frames"] = int(q.shape[0])
                ep_grp.attrs["events"] = json.dumps(events, sort_keys=True)
            manifest_entries.append(
                dict(
                    episode_id=ep_idx,
                    seed=int(rec["seed"]),
                    stratum=rec["stratum"],
                    far_bin=rec.get("far_bin"),
                    frames=int(q.shape[0]),
                    events=events,
                )
            )
    tmp_h5.replace(out_h5)

    # Round-trip fail-closed verification via Clean150TrainReader + SixPhaseH5Sampler + RGB audit
    with Clean150TrainReader(out_h5, subset_path=subset_path) as reader:
        require(reader.num_episodes == len(ordered), "Packed episode count mismatch")
        sampler = SixPhaseH5Sampler(reader)
        rgb_diag = inspect_h5_rgb_encoding(reader, max_episodes=min(10, reader.num_episodes))
        require(rgb_diag["xpl_rgb1_ratio"] == 1.0, f"Expected 100% XPL-RGB1 markers, got {rgb_diag}")
        if verify_color_check:
            require(rgb_diag["color_check_all_passed"], f"Packed H5 RGB color gate failed: {rgb_diag}")
        sampler_manifest = sampler.manifest()
        total_windows = reader.num_windows

    summary = dict(
        dataset_path=str(out_h5),
        dataset_sha256=_file_sha256(out_h5),
        dataset_bytes=int(out_h5.stat().st_size),
        schema=SCHEMA,
        dataset_variant=dataset_variant,
        num_episodes=len(ordered),
        num_windows=int(total_windows),
        by_stratum={
            "edge_pose": sum(1 for r in ordered if r["stratum"] == "edge_pose"),
            "far_placement": sum(1 for r in ordered if r["stratum"] == "far_placement"),
        },
        by_far_bin={
            b: sum(1 for r in ordered if r["stratum"] == "far_placement" and r.get("far_bin") == b)
            for b in FAR_BIN_QUOTAS
        },
        train_seeds=train_seeds,
        rgb_encoding_check=rgb_diag,
        six_phase_sampler=sampler_manifest,
        episodes=manifest_entries,
    )
    summary["manifest_sha256"] = digest(summary)
    return summary


def run_collection(
    *,
    output_dir: str | Path,
    pace_dir: str | Path,
    seeds_path: str | Path = DEFAULT_HARD_TAIL_SEEDS,
    subset_path: str | Path = DEFAULT_SUBSET,
    smoke_only: bool = False,
    save_freq: int = DEFAULT_SAVE_FREQ,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    max_minutes: float | None = None,
    max_cu: float | None = None,
    cu_rate_per_hr: float = 4.82,
    sync_every_accepted: int = 5,
    on_sync=None,
) -> dict:
    """Run native CuRobo ARX-X5 Hard-Tail expert collection with quota stopping, resume & packing."""
    verify_hard_tail_seed_pool(seeds_path, subset_path=subset_path)
    seed_manifest = read(seeds_path)
    candidates = seed_manifest["candidates"]

    out_dir = Path(output_dir).resolve()
    ep_dir = out_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "collection_manifest.json"

    if manifest_path.is_file():
        state = read(manifest_path)
        accepted = list(state.get("accepted", []))
        rejected = list(state.get("rejected", []))
        curobo_builds = int(state.get("curobo_builds", 0))
        curobo_cache_hits = int(state.get("curobo_cache_hits", 0))
    else:
        accepted = []
        rejected = []
        curobo_builds = 0
        curobo_cache_hits = 0

    # Verify already-accepted episode files exist on disk (resume safety)
    valid_accepted = []
    for rec in accepted:
        p = Path(rec["episode_h5"])
        if not p.is_file():
            alt = ep_dir / p.name
            if alt.is_file():
                rec = dict(rec, episode_h5=str(alt))
                p = alt
        if p.is_file():
            valid_accepted.append(rec)
    accepted = valid_accepted
    attempted_seeds = {int(r["seed"]) for r in accepted} | {int(r["seed"]) for r in rejected}

    pace = Path(pace_dir).resolve()
    isolated_asset = prepare_arx_curobo_asset(pace, out_dir / "_arx_curobo_asset")

    # Configure PACE imports & CuRobo planner cache
    orig_cwd = os.getcwd()
    os.chdir(pace)
    for extra in (str(pace), str(pace / "pace/src"), str(pace / "description/utils")):
        if extra not in sys.path:
            sys.path.insert(0, extra)

    import sapien
    import yaml
    from types import SimpleNamespace
    import envs._base_task as base_task_mod
    from envs.handover_block import handover_block
    from envs.robot.planner import CuroboPlanner, MplibPlanner
    from envs.robot.robot import Robot

    planner_cache: dict = {}
    cache_stats = {"builds": curobo_builds, "hits": curobo_cache_hits}

    class CachedCuroboRobot(Robot):
        def set_planner(self, scene=None):
            self.communication_flag = False
            for side in ("left", "right"):
                origin_pose = getattr(self, f"{side}_entity_origion_pose")
                active_names = tuple(getattr(self, f"{side}_arm_joints_name"))
                all_names = tuple(j.get_name() for j in getattr(self, f"{side}_entity").get_active_joints())
                yml_path = str(Path(getattr(self, f"{side}_curobo_yml_path")).resolve())
                key = (
                    tuple(round(float(x), 6) for x in origin_pose.p),
                    tuple(round(float(x), 6) for x in origin_pose.q),
                    active_names,
                    all_names,
                    yml_path,
                )
                if key in planner_cache:
                    cache_stats["hits"] += 1
                    p_obj = planner_cache[key]
                else:
                    cache_stats["builds"] += 1
                    p_obj = CuroboPlanner(origin_pose, list(active_names), list(all_names), yml_path=yml_path)
                    planner_cache[key] = p_obj
                setattr(self, f"{side}_planner", p_obj)
            if self.need_topp:
                raw = getattr(scene, "actual", scene)
                for side in ("left", "right"):
                    mp_obj = MplibPlanner(
                        getattr(self, f"{side}_urdf_path"),
                        getattr(self, f"{side}_srdf_path"),
                        getattr(self, f"{side}_move_group"),
                        getattr(self, f"{side}_entity_origion_pose"),
                        getattr(self, f"{side}_entity"),
                        getattr(self, f"{side}_planner_type"),
                        raw,
                    )
                    setattr(self, f"{side}_mplib_planner", mp_obj)

    orig_robot_cls = base_task_mod.Robot
    base_task_mod.Robot = CachedCuroboRobot

    settings_base = yaml.safe_load((pace / "task_config/demo_clean.yml").read_text())
    camcfg = yaml.safe_load((pace / "task_config/_camera_config.yml").read_text())
    arx_cfg = yaml.safe_load((isolated_asset / "config.yml").read_text())
    head_cam = camcfg[settings_base["camera"]["head_camera_type"]]

    def _make_settings():
        s = deepcopy(settings_base)
        s.update(
            task_name="handover_block",
            task_config="demo_clean",
            embodiment=["ARX-X5", "ARX-X5"],
            dual_arm_embodied=False,
            embodiment_dis=0.6,
            left_robot_file=str(isolated_asset),
            right_robot_file=str(isolated_asset),
            left_embodiment_config=deepcopy(arx_cfg),
            right_embodiment_config=deepcopy(arx_cfg),
            head_camera_h=head_cam["h"],
            head_camera_w=head_cam["w"],
            eval_mode=False,
            need_plan=True,
            save_data=True,
            collect_data=False,
            save_freq=int(save_freq),
            render_freq=0,
            eval_video_log=False,
        )
        s["data_type"] = {
            "rgb": True,
            "qpos": True,
            "endpose": False,
            "depth": False,
            "pointcloud": False,
            "third_view": False,
            "mesh_segmentation": False,
            "actor_segmentation": False,
        }
        s.pop("eval_video_save_dir", None)
        return s

    original_step = sapien.Scene.step
    active_env_ref = SimpleNamespace(env=None, tick=0)

    def compensated_step(scene, *a, **kw):
        cur_env = active_env_ref.env
        ours = cur_env is not None and scene is getattr(cur_env, "scene", None)
        robot = getattr(cur_env, "robot", None) if ours else None
        if ours and robot is not None:
            for entity in (robot.left_entity, robot.right_entity):
                entity.set_qf(entity.compute_passive_force(gravity=True, coriolis_and_centrifugal=True))
        val = original_step(scene, *a, **kw)
        if ours:
            active_env_ref.tick += 1
        return val

    sapien.Scene.step = compensated_step

    class RecordingHandoverBlock(handover_block):
        def __init__(self):
            super().__init__()
            self._rec_drive: list[np.ndarray] = []
            self._rec_jpegs: dict[str, list[bytes]] = {c: [] for c in CAMERAS}
            self._rec_ticks: list[int] = []

        def _take_picture(self):
            if not self.save_data:
                return
            obs = self.get_obs()
            vec = np.asarray(obs["joint_action"]["vector"], dtype=np.float32)
            self._rec_drive.append(vec)
            for cam in CAMERAS:
                rgb = np.asarray(obs["observation"][cam]["rgb"], dtype=np.uint8)
                self._rec_jpegs[cam].append(encode_rgb_jpeg(rgb, quality=jpeg_quality))
            self._rec_ticks.append(int(active_env_ref.tick))
            self.FRAME_IDX += 1

    t_session = time.monotonic()
    stop_reason = "completed"
    accepted_since_sync = 0

    def _save_manifest(cur_quota: dict, cur_stop: str | None = None):
        elapsed_s = time.monotonic() - t_session
        payload = dict(
            stage="STAGE_C1_HARD_TAIL_COLLECT",
            smoke_only=bool(smoke_only),
            seeds_manifest_sha256=seed_manifest["manifest_sha256"],
            curobo_builds=cache_stats["builds"],
            curobo_cache_hits=cache_stats["hits"],
            quota_status=cur_quota,
            accepted_count=len(accepted),
            rejected_count=len(rejected),
            acceptance_rate=round(len(accepted) / max(1, len(accepted) + len(rejected)), 4),
            elapsed_s=round(elapsed_s, 2),
            est_cu=round((elapsed_s / 3600.0) * cu_rate_per_hr, 4),
            stop_reason=cur_stop or "running",
            accepted=accepted,
            rejected=rejected,
        )
        _atomic_save_json(manifest_path, payload)
        return payload

    try:
        for cand in candidates:
            q_status = compute_quota_status(accepted, smoke_only=smoke_only)
            if q_status["complete"]:
                stop_reason = "quota_completed"
                break
            seed = int(cand["seed"])
            if seed in attempted_seeds or not candidate_needed(cand, q_status):
                continue

            elapsed_min = (time.monotonic() - t_session) / 60.0
            est_cu = (elapsed_min / 60.0) * cu_rate_per_hr
            if (max_minutes is not None and elapsed_min >= max_minutes) or (
                max_cu is not None and est_cu >= max_cu
            ):
                stop_reason = "budget_or_time_cap"
                break

            ep_t0 = time.monotonic()
            env = RecordingHandoverBlock()
            active_env_ref.env = env
            active_env_ref.tick = 0
            try:
                random.seed(seed)
                env.setup_demo(now_ep_num=len(accepted), seed=seed, is_test=False, **_make_settings())
                env.play_once()
                plan_ok = bool(getattr(env, "plan_success", False))
                check_ok = bool(env.check_success())
                wall_s = round(time.monotonic() - ep_t0, 2)
                if plan_ok and check_ok:
                    ep_file = ep_dir / f"ep_{len(accepted):03d}_seed_{seed}.h5"
                    ep_meta = validate_and_write_episode_h5(
                        ep_file,
                        seed=seed,
                        stratum=cand["stratum"],
                        far_bin=cand.get("far_bin"),
                        drive_target=np.stack(env._rec_drive, axis=0),
                        rgb_jpegs=env._rec_jpegs,
                        saved_ticks=env._rec_ticks,
                    )
                    ep_meta["wall_seconds"] = wall_s
                    ep_meta["physics_ticks"] = int(active_env_ref.tick)
                    accepted.append(ep_meta)
                    attempted_seeds.add(seed)
                    accepted_since_sync += 1
                    q_after = compute_quota_status(accepted, smoke_only=smoke_only)
                    _save_manifest(q_after)
                    print(
                        f"[COLLECT ACCEPT] {q_after['total_done']}/{q_after['total_target']} "
                        f"seed={seed} stratum={cand['stratum']} bin={cand.get('far_bin')} "
                        f"frames={ep_meta['frames']} wall={wall_s}s "
                        f"(edge={q_after['edge_done']}/{q_after['edge_target']}, "
                        f"far={q_after['far_done']}/{q_after['far_target']}, "
                        f"builds={cache_stats['builds']}, hits={cache_stats['hits']})",
                        flush=True,
                    )
                    if on_sync is not None and (accepted_since_sync >= sync_every_accepted or q_after["complete"]):
                        on_sync(f"acc_{q_after['total_done']}")
                        accepted_since_sync = 0
                else:
                    rej = dict(
                        seed=seed,
                        stratum=cand["stratum"],
                        far_bin=cand.get("far_bin"),
                        reason=("plan_failed" if not plan_ok else "check_success_false"),
                        frames=len(env._rec_drive),
                        wall_seconds=wall_s,
                    )
                    rejected.append(rej)
                    attempted_seeds.add(seed)
                    _save_manifest(compute_quota_status(accepted, smoke_only=smoke_only))
                    print(
                        f"[COLLECT REJECT] seed={seed} stratum={cand['stratum']} reason={rej['reason']} wall={wall_s}s",
                        flush=True,
                    )
            except Exception as exc:
                wall_s = round(time.monotonic() - ep_t0, 2)
                rej = dict(
                    seed=seed,
                    stratum=cand["stratum"],
                    far_bin=cand.get("far_bin"),
                    reason=f"exception:{type(exc).__name__}",
                    detail=str(exc),
                    traceback=traceback.format_exc()[-800:],
                    wall_seconds=wall_s,
                )
                rejected.append(rej)
                attempted_seeds.add(seed)
                _save_manifest(compute_quota_status(accepted, smoke_only=smoke_only))
                print(
                    f"[COLLECT EXCEPTION] seed={seed} stratum={cand['stratum']} err={type(exc).__name__}: {exc}",
                    flush=True,
                )
            finally:
                active_env_ref.env = None
                try:
                    if getattr(env, "scene", None) is not None:
                        env.close_env(clear_cache=True)
                except Exception:
                    pass
        else:
            q_end = compute_quota_status(accepted, smoke_only=smoke_only)
            stop_reason = "quota_completed" if q_end["complete"] else "candidates_exhausted"
    finally:
        sapien.Scene.step = original_step
        base_task_mod.Robot = orig_robot_cls
        os.chdir(orig_cwd)

    final_quota = compute_quota_status(accepted, smoke_only=smoke_only)
    final_manifest = _save_manifest(final_quota, cur_stop=stop_reason)

    packed_summary = None
    if final_quota["complete"]:
        h5_name = (
            "arx-handover-block-hard-tail-smoke-train.h5"
            if smoke_only
            else "arx-handover-block-hard-tail-60-train.h5"
        )
        packed_summary = pack_hard_tail_h5(
            accepted,
            out_dir / h5_name,
            subset_path=subset_path,
            dataset_variant=("hard-tail-smoke-train-only-v1" if smoke_only else DATASET_VARIANT),
        )
        _atomic_save_json(out_dir / "hard_tail_60_summary.json", packed_summary)
        print(
            f"[PACKED H5 READY] {packed_summary['dataset_path']} | eps={packed_summary['num_episodes']} "
            f"windows={packed_summary['num_windows']} sha256={packed_summary['dataset_sha256'][:16]} "
            f"xpl_rgb1={packed_summary['rgb_encoding_check']['xpl_rgb1_ratio']} "
            f"color_pass={packed_summary['rgb_encoding_check']['color_check_all_passed']}",
            flush=True,
        )

    if on_sync is not None:
        on_sync("final")

    return dict(
        collection_manifest=final_manifest,
        packed_summary=packed_summary,
        stop_reason=stop_reason,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--pace-dir", required=True, type=Path)
    parser.add_argument("--seeds", default=DEFAULT_HARD_TAIL_SEEDS, type=Path)
    parser.add_argument("--subset", default=DEFAULT_SUBSET, type=Path)
    parser.add_argument("--smoke-only", action="store_true", help="Collect only 1 far + 1 edge smoke episodes")
    parser.add_argument("--save-freq", type=int, default=DEFAULT_SAVE_FREQ)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--max-cu", type=float, default=None)
    parser.add_argument("--cu-rate-per-hr", type=float, default=4.82)
    args = parser.parse_args(argv)
    res = run_collection(
        output_dir=args.output_dir,
        pace_dir=args.pace_dir,
        seeds_path=args.seeds,
        subset_path=args.subset,
        smoke_only=args.smoke_only,
        save_freq=args.save_freq,
        max_minutes=args.max_minutes,
        max_cu=args.max_cu,
        cu_rate_per_hr=args.cu_rate_per_hr,
    )
    print(json.dumps(dict(stop_reason=res["stop_reason"], quota=res["collection_manifest"]["quota_status"]), indent=2))


if __name__ == "__main__":
    main()

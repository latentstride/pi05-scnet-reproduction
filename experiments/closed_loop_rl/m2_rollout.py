"""M2 multi-sample rollout collector and (chosen, rejected) preference-pair exporter."""

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from experiments.closed_loop_rl.hard_seeds import DEFAULT_OUTPUT as DEFAULT_SUBSET
from experiments.closed_loop_rl.hard_seeds import verify_hard_subset
from experiments.closed_loop_rl.reward import build_preference_pairs, evaluate_episode
from experiments.closed_loop_rl.rollout_episode import (
    DEFAULT_NOISE_MODE,
    DEFAULT_WRIST_ROLL_SCALE,
    VALID_NOISE_MODES,
    compute_query_offset,
)
from experiments.transfer_events.common import IDENTITY, ROOT, digest, read, require, save, sha

DEFAULT_SAMPLING_PROFILES = (
    dict(rollout_index=1, policy_seed=101, action_noise_std=0.0, label="diff_seed_101"),
    dict(rollout_index=2, policy_seed=202, action_noise_std=0.0, label="diff_seed_202"),
    dict(rollout_index=3, policy_seed=303, action_noise_std=0.0, label="diff_seed_303"),
    dict(rollout_index=4, policy_seed=404, action_noise_std=0.0025, label="diff_404_noise25e4"),
    dict(rollout_index=5, policy_seed=505, action_noise_std=0.005, label="diff_505_noise5e3"),
)
HIGH_MARGIN_THRESHOLD = 1.5


def _atomic_save(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    save(tmp, obj)
    tmp.replace(path)


def _atomic_write_text(path, text):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def load_sampling_profiles(profiles_arg):
    """Parse custom sampling profiles from a JSON string, a JSON file path, or a Python sequence."""
    if profiles_arg is None:
        return list(DEFAULT_SAMPLING_PROFILES)
    if isinstance(profiles_arg, (list, tuple)):
        items = list(profiles_arg)
    elif isinstance(profiles_arg, Path):
        data = read(profiles_arg)
        items = data["profiles"] if isinstance(data, dict) and "profiles" in data else data
    elif isinstance(profiles_arg, str):
        stripped = profiles_arg.strip()
        if stripped.startswith("[") or stripped.startswith("{"):
            data = json.loads(stripped)
        else:
            p = Path(stripped[1:] if stripped.startswith("@") else stripped)
            data = read(p)
        items = data["profiles"] if isinstance(data, dict) and "profiles" in data else data
    else:
        raise ValueError(f"Unsupported sampling profiles specification: {type(profiles_arg).__name__}")
    require(isinstance(items, list) and len(items) > 0, "sampling profiles must be a non-empty list")
    require(all(isinstance(item, dict) for item in items), "each sampling profile must be a dict")
    return items


def _load_records_arg(records_or_path):
    if records_or_path is None:
        return []
    if isinstance(records_or_path, (str, Path)):
        p = Path(records_or_path)
        if p.suffix == ".jsonl":
            return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        data = read(p)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and "per_seed" in data:
            return data["per_seed"]
        raise ValueError(f"Unsupported M1 records format in {p}")
    return list(records_or_path)


def select_target_seeds(
    m1_records_or_path,
    *,
    subset_path=DEFAULT_SUBSET,
    include_borderline=True,
    max_seeds=14,
):
    """Select failed (and optionally borderline) RL_TRAIN seeds for M2 multi-sampling."""
    require(type(max_seeds) is int and max_seeds > 0, "max_seeds must be positive int")
    verify_hard_subset(subset_path)
    subset = read(subset_path)
    allowed_train = set(subset["splits"]["RL_TRAIN"])

    records = _load_records_arg(m1_records_or_path)
    candidates = []
    seen = set()
    for rec in records:
        seed = int(rec["seed"])
        if seed not in allowed_train or seed in seen:
            continue
        is_fail = not bool(rec["native_success"])
        is_border = rec.get("outcome_class") == "borderline_success"
        if is_fail or (include_borderline and is_border):
            seen.add(seed)
            candidates.append(
                (
                    0 if is_fail else 1,
                    float(rec["total_reward"]),
                    seed,
                )
            )
    candidates.sort()
    return [seed for _, _, seed in candidates[:max_seeds]]


def build_m2_schedule(
    target_seeds,
    *,
    profiles=DEFAULT_SAMPLING_PROFILES,
    subset_path=DEFAULT_SUBSET,
    chunk_k=15,
    max_actions=600,
    noise_mode=DEFAULT_NOISE_MODE,
    wrist_roll_scale=DEFAULT_WRIST_ROLL_SCALE,
):
    """Build deterministic M2 multi-sample rollout schedule strictly restricted to RL_TRAIN."""
    verify_hard_subset(subset_path)
    subset = read(subset_path)
    allowed_train = set(subset["splits"]["RL_TRAIN"])
    rec_by_seed = {int(r["seed"]): r for r in subset["records"]}

    seeds = [int(s) for s in target_seeds]
    require(len(seeds) > 0 and len(set(seeds)) == len(seeds), "target_seeds must be non-empty unique ints")
    require(set(seeds).issubset(allowed_train), "M2 leakage guard: all target seeds must be in RL_TRAIN")
    parsed_profiles = load_sampling_profiles(profiles)
    require(noise_mode in VALID_NOISE_MODES, f"unsupported noise_mode: {noise_mode}")
    require(
        math.isfinite(wrist_roll_scale) and 0.0 <= wrist_roll_scale <= 1.0,
        "wrist_roll_scale must be in [0, 1]",
    )

    offsets = set()
    norm_profiles = []
    for prof in parsed_profiles:
        ri = int(prof["rollout_index"])
        ps = int(prof["policy_seed"])
        std = float(prof.get("action_noise_std", 0.0))
        p_mode = str(prof.get("noise_mode", noise_mode))
        p_wscale = float(prof.get("wrist_roll_scale", wrist_roll_scale))
        require(math.isfinite(std) and 0.0 <= std <= 0.05, "bad action_noise_std in profile")
        require(p_mode in VALID_NOISE_MODES, f"unsupported noise_mode in profile: {p_mode}")
        require(
            math.isfinite(p_wscale) and 0.0 <= p_wscale <= 1.0,
            "bad wrist_roll_scale in profile",
        )
        off = compute_query_offset(ps, ri)
        require(off not in offsets, f"duplicate query_offset for profile {prof}")
        offsets.add(off)
        norm_profiles.append(
            dict(
                rollout_index=ri,
                policy_seed=ps,
                action_noise_std=std,
                noise_mode=p_mode,
                wrist_roll_scale=p_wscale,
                query_offset=off,
                label=str(prof.get("label", f"r{ri:02d}_ps{ps}")),
            )
        )

    jobs = []
    ordinal = 0
    for seed in seeds:
        meta = rec_by_seed[seed]
        for prof in norm_profiles:
            jobs.append(
                dict(
                    ordinal=ordinal,
                    job_id=f"m2-seed-{seed}-r{prof['rollout_index']:02d}-ps{prof['policy_seed']}",
                    scene_seed=seed,
                    split="RL_TRAIN",
                    stratum=meta["stratum"],
                    rollout_index=prof["rollout_index"],
                    policy_seed=prof["policy_seed"],
                    query_offset=prof["query_offset"],
                    action_noise_std=prof["action_noise_std"],
                    noise_mode=prof["noise_mode"],
                    wrist_roll_scale=prof["wrist_roll_scale"],
                    profile_label=prof["label"],
                    chunk_k=int(chunk_k),
                    max_actions=int(max_actions),
                )
            )
            ordinal += 1

    payload = dict(
        stage="M2_ROLLOUT",
        subset_sha256=subset["manifest_sha256"],
        target_seeds=seeds,
        noise_mode=str(noise_mode),
        wrist_roll_scale=float(wrist_roll_scale),
        profiles=norm_profiles,
        model_identity=dict(
            base_revision=IDENTITY["base_revision"],
            weights_revision=IDENTITY["weights_revision"],
            norm_sha256=IDENTITY["norm_sha256"],
            step=IDENTITY["step"],
            denoise_steps=IDENTITY["denoise_steps"],
        ),
        jobs=jobs,
    )
    payload["schedule_sha256"] = digest(payload)
    return payload


def _done_marker(job_dir):
    return job_dir / "done.json"


def _failed_marker(job_dir):
    return job_dir / "failed.json"


def load_completed_m2(output_root, schedule):
    """Load verified completed M2 rollout records for breakpoint resume."""
    episodes_dir = Path(output_root) / "episodes"
    expected_by_id = {j["job_id"]: j for j in schedule["jobs"]}
    completed = {}
    if not episodes_dir.is_dir():
        return completed
    for job_id, job in expected_by_id.items():
        job_dir = episodes_dir / job_id
        marker_path = _done_marker(job_dir)
        if not marker_path.is_file():
            continue
        try:
            marker = read(marker_path)
            if (
                marker.get("status") != "completed"
                or marker.get("job_id") != job_id
                or marker.get("scene_seed") != job["scene_seed"]
                or marker.get("schedule_sha256") != schedule["schedule_sha256"]
            ):
                continue
            rec = read(job_dir / "reward_record.json")
            require(int(rec["seed"]) == job["scene_seed"], "seed mismatch")
            completed[job_id] = rec
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return completed


def _default_subprocess_runner(job, native_out, *, runtime_root, pace_dir, port, timeout_s):
    cmd = [
        sys.executable,
        "-u",
        "-B",
        "-m",
        "experiments.closed_loop_rl.rollout_episode",
        str(ROOT),
        str(native_out),
        str(job["scene_seed"]),
        "--runtime-root",
        str(runtime_root),
        "--pace-dir",
        str(pace_dir),
        "--port",
        str(port),
        "--chunk-k",
        str(job["chunk_k"]),
        "--max-actions",
        str(job["max_actions"]),
        "--policy-seed",
        str(job["policy_seed"]),
        "--rollout-index",
        str(job["rollout_index"]),
        "--action-noise-std",
        str(job["action_noise_std"]),
        "--noise-mode",
        str(job.get("noise_mode", DEFAULT_NOISE_MODE)),
        "--wrist-roll-scale",
        str(job.get("wrist_roll_scale", DEFAULT_WRIST_ROLL_SCALE)),
    ]
    native_out.parent.mkdir(parents=True, exist_ok=True)
    log_path = native_out.parent.parent / "client.log"
    with log_path.open("wb") as stream:
        subprocess.run(
            cmd,
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=timeout_s,
            check=True,
        )


def validate_preference_pairs(pairs, *, allowed_seeds, min_margin=0.5):
    """Fail-closed validation of exported preference pairs before downstream RFT / DPO-LoRA."""
    allowed = {int(s) for s in allowed_seeds}
    seen_keys = set()
    for p in pairs:
        seed = int(p["seed"])
        require(seed in allowed, f"preference pair seed {seed} outside allowed RL_TRAIN")
        chosen = p["chosen"]
        rejected = p["rejected"]
        cid = chosen["rollout_id"]
        rid = rejected["rollout_id"]
        require(bool(cid) and bool(rid) and cid != rid, "invalid rollout IDs in preference pair")
        key = (seed, cid, rid)
        require(key not in seen_keys, f"duplicate preference pair {key}")
        seen_keys.add(key)

        rc = float(chosen["total_reward"])
        rr = float(rejected["total_reward"])
        diff = rc - rr
        require(diff >= min_margin - 1e-6, f"pair margin below min_margin: {diff}")
        require(abs(float(p["reward_margin"]) - diff) <= 1e-3, "reward_margin arithmetic mismatch")
        require(
            not (bool(rejected["native_success"]) and not bool(chosen["native_success"])),
            "invariant violation: failed rollout chosen over official success",
        )
    return True


def _write_jsonl(path, items):
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))
    tmp.replace(path)


def summarize_m2(all_records, pairs, schedule, *, pairs_path=None, failed_jobs=None):
    by_seed = defaultdict(list)
    for rec in all_records:
        by_seed[int(rec["seed"])].append(rec)

    per_seed = []
    recovered_seeds = []
    for seed in schedule["target_seeds"]:
        recs = by_seed.get(seed, [])
        succ = sum(bool(r["native_success"]) for r in recs)
        rewards = [float(r["total_reward"]) for r in recs]
        seed_pairs = [p for p in pairs if p["seed"] == seed]
        seed_true_success_pairs = [p for p in seed_pairs if bool(p["chosen"]["native_success"])]
        if succ > 0:
            recovered_seeds.append(seed)
        per_seed.append(
            dict(
                seed=seed,
                rollouts=len(recs),
                success_count=succ,
                min_reward=round(min(rewards), 4) if rewards else None,
                max_reward=round(max(rewards), 4) if rewards else None,
                pairs_count=len(seed_pairs),
                true_success_pairs_count=len(seed_true_success_pairs),
                outcomes=dict(sorted(Counter(r["outcome_class"] for r in recs).items())),
            )
        )

    pair_types = dict(sorted(Counter(p["pair_type"] for p in pairs).items()))
    high_margin = [p for p in pairs if float(p["reward_margin"]) >= HIGH_MARGIN_THRESHOLD]

    true_success_pairs = [p for p in pairs if bool(p["chosen"]["native_success"])]
    true_success_over_failure_pairs = [
        p for p in true_success_pairs if not bool(p["rejected"]["native_success"])
    ]
    true_success_high_margin = [
        p for p in true_success_pairs if float(p["reward_margin"]) >= HIGH_MARGIN_THRESHOLD
    ]
    failure_over_failure_pairs = [
        p
        for p in pairs
        if not bool(p["chosen"]["native_success"]) and not bool(p["rejected"]["native_success"])
    ]
    true_success_covers_far = any(
        p["pair_type"] == "success_over_far_x_undershoot" for p in true_success_pairs
    )
    true_success_covers_collision = any(
        p["pair_type"] == "success_over_pre_approach_collision" for p in true_success_pairs
    )
    true_success_pair_types = dict(sorted(Counter(p["pair_type"] for p in true_success_pairs).items()))
    failure_over_failure_pair_types = dict(
        sorted(Counter(p["pair_type"] for p in failure_over_failure_pairs).items())
    )

    m2_only = [r for r in all_records if str(r.get("rollout_id", "")).startswith("m2-")]
    by_profile = []
    for prof in schedule.get("profiles", []):
        label = prof["label"]
        precs = [r for r in m2_only if r.get("profile_label") == label]
        by_profile.append(
            dict(
                label=label,
                rollout_index=prof["rollout_index"],
                policy_seed=prof["policy_seed"],
                action_noise_std=prof["action_noise_std"],
                noise_mode=prof.get("noise_mode", schedule.get("noise_mode", DEFAULT_NOISE_MODE)),
                wrist_roll_scale=prof.get(
                    "wrist_roll_scale", schedule.get("wrist_roll_scale", DEFAULT_WRIST_ROLL_SCALE)
                ),
                completed=len(precs),
                success_count=sum(bool(r["native_success"]) for r in precs),
            )
        )

    failed_list = list(failed_jobs or [])

    return dict(
        stage="M2_ROLLOUT",
        schedule_sha256=schedule["schedule_sha256"],
        subset_sha256=schedule["subset_sha256"],
        noise_mode=schedule.get("noise_mode", DEFAULT_NOISE_MODE),
        wrist_roll_scale=schedule.get("wrist_roll_scale", DEFAULT_WRIST_ROLL_SCALE),
        target_seeds=schedule["target_seeds"],
        planned_rollouts=len(schedule["jobs"]),
        completed_m2_rollouts=len(m2_only),
        failed_m2_rollouts=len(failed_list),
        failed_jobs=failed_list,
        total_records_with_baseline=len(all_records),
        recovered_seeds=recovered_seeds,
        pairs_total=len(pairs),
        high_margin_pairs_ge_1_5=len(high_margin),
        true_success_pair_count=len(true_success_pairs),
        true_success_over_failure_count=len(true_success_over_failure_pairs),
        true_success_high_margin_ge_1_5=len(true_success_high_margin),
        true_success_covers_far=true_success_covers_far,
        true_success_covers_collision=true_success_covers_collision,
        failure_over_failure_pair_count=len(failure_over_failure_pairs),
        pair_type_counts=pair_types,
        true_success_pair_type_counts=true_success_pair_types,
        failure_over_failure_pair_type_counts=failure_over_failure_pair_types,
        by_profile=by_profile,
        pairs_sha256=sha(pairs_path) if pairs_path and Path(pairs_path).is_file() else digest(pairs),
        gate=dict(
            min_high_margin_pairs=20,
            high_margin_ok=len(true_success_high_margin) >= 20,
            covers_far_x_undershoot=true_success_covers_far,
            covers_pre_approach_collision=true_success_covers_collision,
            true_success_covers_far=true_success_covers_far,
            true_success_covers_collision=true_success_covers_collision,
            ready_for_m3=(
                len(true_success_high_margin) >= 20
                and true_success_covers_far
                and true_success_covers_collision
            ),
        ),
        per_seed=per_seed,
    )


def render_m2_markdown(summary):
    lines = [
        "# M2 多采样 Rollout 与偏好对收集报告",
        "",
        f"- 目标种子数：`{len(summary['target_seeds'])}`（`{summary['target_seeds']}`）",
        f"- 探索配置：`noise_mode={summary.get('noise_mode')}`, `wrist_roll_scale={summary.get('wrist_roll_scale')}`",
        f"- 计划 Rollout：`{summary['planned_rollouts']}`，已完成 M2：`{summary['completed_m2_rollouts']}`，异常/超时：`{summary.get('failed_m2_rollouts', 0)}`，含基线总轨迹：`{summary['total_records_with_baseline']}`",
        f"- 产出成功轨迹的种子：`{len(summary['recovered_seeds'])}/{len(summary['target_seeds'])}`",
        f"- 偏好对总数：**`{summary['pairs_total']}`**（其中严格真成功 `chosen.native_success=True`：**`{summary['true_success_pair_count']}`**，高间隔 `ΔR >= 1.5` 真成功对：**`{summary['true_success_high_margin_ge_1_5']}`**；全失败 `failure_over_failure`：**`{summary['failure_over_failure_pair_count']}`**）",
        f"- 真成功双靶心覆盖：`pre_approach_collision={summary['true_success_covers_collision']}`，`far_x_undershoot={summary['true_success_covers_far']}`",
        f"- `pairs_sha256`: `{summary['pairs_sha256']}`",
        f"- 偏好对类型分布（全部）：`{summary['pair_type_counts']}`",
        f"- 偏好对类型分布（真成功）：`{summary['true_success_pair_type_counts']}`",
        "",
        "## 分种子收集统计",
        "",
        "|seed|总轨迹|成功数|最低奖励|最高奖励|总偏好对|真成功对|归因分布|",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary["per_seed"]:
        lines.append(
            f"|{row['seed']}|{row['rollouts']}|{row['success_count']}|"
            f"{row['min_reward']}|{row['max_reward']}|{row['pairs_count']}|"
            f"{row.get('true_success_pairs_count', 0)}|`{row['outcomes']}`|"
        )
    if summary.get("by_profile"):
        lines.extend(
            [
                "",
                "## 分档位（sigma）统计",
                "",
                "|label|rollout_index|policy_seed|sigma|已完成|成功数|",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for prow in summary["by_profile"]:
            lines.append(
                f"|`{prow['label']}`|{prow['rollout_index']}|{prow['policy_seed']}|"
                f"{prow['action_noise_std']:.4f}|{prow['completed']}|{prow['success_count']}|"
            )
    return "\n".join(lines) + "\n"


def _flush_m2_outputs(
    out_root,
    *,
    schedule,
    m1_records,
    completed,
    failed_jobs,
    allowed_train,
    min_margin,
    max_pairs_per_seed,
):
    target_set = set(schedule["target_seeds"])
    combined = []
    seen_ids = set()
    for base_rec in _load_records_arg(m1_records):
        seed = int(base_rec["seed"])
        rid = str(base_rec.get("rollout_id", f"m1-seed-{seed}"))
        if seed in target_set and rid not in seen_ids:
            seen_ids.add(rid)
            combined.append(dict(base_rec, rollout_id=rid))
    for job in schedule["jobs"]:
        jid = job["job_id"]
        if jid in completed and jid not in seen_ids:
            seen_ids.add(jid)
            combined.append(completed[jid])

    pairs = build_preference_pairs(
        combined,
        min_margin=min_margin,
        require_same_seed=True,
        max_pairs_per_seed=max_pairs_per_seed,
    )
    validate_preference_pairs(pairs, allowed_seeds=allowed_train, min_margin=min_margin)

    records_path = out_root / "m2_records.jsonl"
    pairs_path = out_root / "preference_pairs.jsonl"
    _write_jsonl(records_path, combined)
    _write_jsonl(pairs_path, pairs)
    summary = summarize_m2(
        combined,
        pairs,
        schedule,
        pairs_path=pairs_path,
        failed_jobs=failed_jobs,
    )
    _atomic_save(out_root / "m2_summary.json", summary)
    _atomic_write_text(out_root / "m2_report.md", render_m2_markdown(summary))
    return summary


def run_m2(
    output_root,
    *,
    schedule,
    m1_records=None,
    subset_path=DEFAULT_SUBSET,
    runner=None,
    resume=True,
    max_episodes=None,
    min_margin=0.5,
    max_pairs_per_seed=6,
    runtime_root=None,
    pace_dir=None,
    port=52060,
    timeout_s=420,
    stop_on_error=False,
    on_job_end=None,
):
    """Execute or resume M2 multi-sample rollouts and export validated preference_pairs.jsonl."""
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    _atomic_save(out_root / "m2_schedule.json", schedule)

    verify_hard_subset(subset_path)
    allowed_train = set(read(subset_path)["splits"]["RL_TRAIN"])
    require(
        set(schedule["target_seeds"]).issubset(allowed_train),
        "M2 leakage guard: schedule contains non-RL_TRAIN seeds",
    )

    completed = load_completed_m2(out_root, schedule) if resume else {}
    failed_jobs = []
    attempted_this_call = 0

    def _flush():
        return _flush_m2_outputs(
            out_root,
            schedule=schedule,
            m1_records=m1_records,
            completed=completed,
            failed_jobs=failed_jobs,
            allowed_train=allowed_train,
            min_margin=min_margin,
            max_pairs_per_seed=max_pairs_per_seed,
        )

    try:
        for job in schedule["jobs"]:
            job_id = job["job_id"]
            if job_id in completed:
                continue
            if max_episodes is not None and attempted_this_call >= max_episodes:
                break

            job_dir = out_root / "episodes" / job_id
            if job_dir.exists():
                shutil.rmtree(job_dir)
            job_dir.mkdir(parents=True)
            native_out = job_dir / "native" / f"seed-{job['scene_seed']}"
            t0 = time.monotonic()
            job_noise_mode = job.get("noise_mode", schedule.get("noise_mode", DEFAULT_NOISE_MODE))
            job_wrist_scale = float(
                job.get("wrist_roll_scale", schedule.get("wrist_roll_scale", DEFAULT_WRIST_ROLL_SCALE))
            )

            rec = None
            fail_entry = None
            try:
                if runner is not None:
                    runner(job, native_out)
                else:
                    require(runtime_root is not None and pace_dir is not None, "runtime_root and pace_dir required")
                    _default_subprocess_runner(
                        job,
                        native_out,
                        runtime_root=runtime_root,
                        pace_dir=pace_dir,
                        port=port,
                        timeout_s=timeout_s,
                    )

                rec = evaluate_episode(native_out, rollout_id=job_id)
                rec["wall_seconds"] = round(time.monotonic() - t0, 3)
                rec["job_id"] = job_id
                rec["policy_seed"] = job["policy_seed"]
                rec["rollout_index"] = job["rollout_index"]
                rec["query_offset"] = job["query_offset"]
                rec["action_noise_std"] = job["action_noise_std"]
                rec["noise_mode"] = job_noise_mode
                rec["wrist_roll_scale"] = job_wrist_scale
                rec["profile_label"] = job["profile_label"]
                _atomic_save(job_dir / "reward_record.json", rec)

                marker = dict(
                    status="completed",
                    job_id=job_id,
                    scene_seed=job["scene_seed"],
                    schedule_sha256=schedule["schedule_sha256"],
                    policy_seed=job["policy_seed"],
                    rollout_index=job["rollout_index"],
                    action_noise_std=job["action_noise_std"],
                    noise_mode=job_noise_mode,
                    wrist_roll_scale=job_wrist_scale,
                    total_reward=rec["total_reward"],
                    outcome_class=rec["outcome_class"],
                    completed_utc=time.time(),
                )
                _atomic_save(_done_marker(job_dir), marker)
                completed[job_id] = rec
            except Exception as exc:
                status = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "error"
                fail_entry = dict(
                    status=status,
                    job_id=job_id,
                    scene_seed=job["scene_seed"],
                    schedule_sha256=schedule["schedule_sha256"],
                    policy_seed=job["policy_seed"],
                    rollout_index=job["rollout_index"],
                    action_noise_std=job["action_noise_std"],
                    noise_mode=job_noise_mode,
                    wrist_roll_scale=job_wrist_scale,
                    wall_seconds=round(time.monotonic() - t0, 3),
                    error_type=type(exc).__name__,
                    error_message=str(exc)[:500],
                    failed_utc=time.time(),
                )
                _atomic_save(_failed_marker(job_dir), fail_entry)
                failed_jobs.append(fail_entry)
                print(
                    f"[M2 WARNING] {job_id} {status}: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                if stop_on_error:
                    raise

            attempted_this_call += 1
            if on_job_end is not None:
                should_continue = on_job_end(job, rec, fail_entry, _flush)
                if should_continue is False:
                    break
    finally:
        summary = _flush()
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--m1-records", type=Path, help="Path to m1_records.jsonl for auto target selection & baseline pairing")
    parser.add_argument("--seeds", type=int, nargs="*", help="Explicit RL_TRAIN seeds (overrides auto selection)")
    parser.add_argument("--max-seeds", type=int, default=14)
    parser.add_argument("--exclude-borderline", action="store_true")
    parser.add_argument("--subset", type=Path, default=DEFAULT_SUBSET)
    parser.add_argument(
        "--profiles-json",
        help="Custom sampling profiles as inline JSON list or path/@path to JSON file",
    )
    parser.add_argument("--noise-mode", choices=VALID_NOISE_MODES, default=DEFAULT_NOISE_MODE)
    parser.add_argument("--wrist-roll-scale", type=float, default=DEFAULT_WRIST_ROLL_SCALE)
    parser.add_argument("--min-margin", type=float, default=0.5)
    parser.add_argument("--max-pairs-per-seed", type=int, default=6)
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--pace-dir", type=Path)
    parser.add_argument("--port", type=int, default=52060)
    parser.add_argument("--timeout-s", type=int, default=420)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Write m2_schedule.json only")
    args = parser.parse_args(argv)

    if args.seeds:
        target_seeds = args.seeds
    else:
        require(args.m1_records is not None, "pass --m1-records or explicit --seeds")
        target_seeds = select_target_seeds(
            args.m1_records,
            subset_path=args.subset,
            include_borderline=not args.exclude_borderline,
            max_seeds=args.max_seeds,
        )

    profiles = load_sampling_profiles(args.profiles_json) if args.profiles_json else DEFAULT_SAMPLING_PROFILES
    schedule = build_m2_schedule(
        target_seeds,
        profiles=profiles,
        subset_path=args.subset,
        noise_mode=args.noise_mode,
        wrist_roll_scale=args.wrist_roll_scale,
    )
    if args.dry_run:
        args.output_root.mkdir(parents=True, exist_ok=True)
        _atomic_save(args.output_root / "m2_schedule.json", schedule)
        print("DRY_RUN:", args.output_root / "m2_schedule.json", "jobs:", len(schedule["jobs"]))
        return

    summary = run_m2(
        args.output_root,
        schedule=schedule,
        m1_records=args.m1_records,
        subset_path=args.subset,
        resume=not args.no_resume,
        max_episodes=args.max_episodes,
        min_margin=args.min_margin,
        max_pairs_per_seed=args.max_pairs_per_seed,
        runtime_root=args.runtime_root,
        pace_dir=args.pace_dir,
        port=args.port,
        timeout_s=args.timeout_s,
        stop_on_error=args.stop_on_error,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""M1 baseline evaluation runner & aggregator for Hard Subset (default: RL_TRAIN 20 seeds)."""

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.closed_loop_rl.hard_seeds import DEFAULT_OUTPUT as DEFAULT_SUBSET
from experiments.closed_loop_rl.hard_seeds import verify_hard_subset
from experiments.closed_loop_rl.reward import evaluate_episode
from experiments.closed_loop_rl.rollout_episode import BASELINE_POLICY_SEED
from experiments.transfer_events.common import IDENTITY, ROOT, digest, read, require, save

VALID_SPLITS = ("RL_TRAIN", "RL_VAL", "ALL")


def build_m1_schedule(
    split="RL_TRAIN",
    *,
    subset_path=DEFAULT_SUBSET,
    chunk_k=15,
    max_actions=600,
    policy_seed=BASELINE_POLICY_SEED,
):
    """Build deterministic M1 baseline schedule from verified hard_subset.json."""
    require(split in VALID_SPLITS, f"unknown split {split}")
    verify_hard_subset(subset_path)
    subset = read(subset_path)

    records = subset["records"]
    if split != "ALL":
        records = [r for r in records if r["split"] == split]

    jobs = []
    for ordinal, rec in enumerate(records):
        seed = int(rec["seed"])
        jobs.append(
            dict(
                ordinal=ordinal,
                job_id=f"m1-{rec['split'].lower()}-seed-{seed}",
                scene_seed=seed,
                split=rec["split"],
                stratum=rec["stratum"],
                far_bin=rec["far_bin"],
                tgt_x=rec["tgt_x"],
                edge_score=rec["edge_score"],
                policy_seed=int(policy_seed),
                rollout_index=0,
                action_noise_std=0.0,
                chunk_k=int(chunk_k),
                max_actions=int(max_actions),
            )
        )

    payload = dict(
        stage="M1_BASELINE",
        split=split,
        subset_sha256=subset["manifest_sha256"],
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


def load_completed_m1(output_root, schedule):
    """Load verified completed M1 episode records for breakpoint resume."""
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
            rec_path = job_dir / "reward_record.json"
            rec = read(rec_path)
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


def _group_metrics(records):
    n = len(records)
    if n == 0:
        return dict(n=0)
    rewards = [float(r["total_reward"]) for r in records]
    succ = sum(bool(r["native_success"]) for r in records)
    grasp = sum(bool(r["grasped"]) for r in records)
    xfer = sum(bool(r["transferred_to_right"]) for r in records)
    far_us = sum(bool(r["far_x_undershoot"]) for r in records)
    pre_col = sum(bool(r["pre_approach_collision"]) for r in records)
    border = sum(r["outcome_class"] == "borderline_success" for r in records)
    counts = dict(sorted(Counter(r["outcome_class"] for r in records).items()))
    pcts = np.percentile(rewards, [25, 50, 75]).tolist()
    return dict(
        n=n,
        success_count=succ,
        success_rate=round(succ / n, 4),
        grasp_rate=round(grasp / n, 4),
        transfer_rate=round(xfer / n, 4),
        far_x_undershoot_count=far_us,
        far_x_undershoot_rate=round(far_us / n, 4),
        pre_approach_collision_count=pre_col,
        pre_approach_collision_rate=round(pre_col / n, 4),
        borderline_success_count=border,
        borderline_success_rate=round(border / n, 4),
        outcome_counts=counts,
        reward_stats=dict(
            min=round(min(rewards), 4),
            p25=round(pcts[0], 4),
            p50=round(pcts[1], 4),
            mean=round(float(np.mean(rewards)), 4),
            p75=round(pcts[2], 4),
            max=round(max(rewards), 4),
        ),
        dx_mm_mean=round(float(np.mean([r["dx_mm"] for r in records])), 2),
        xy_mm_mean=round(float(np.mean([r["xy_mm"] for r in records])), 2),
    )


def summarize_m1(records, schedule):
    """Aggregate M1 baseline metrics, stratum breakdown, and M2 target seed recommendations."""
    job_by_seed = {j["scene_seed"]: j for j in schedule["jobs"]}
    enriched = []
    for rec in records:
        job = job_by_seed.get(int(rec["seed"]))
        item = dict(rec)
        if job:
            item["stratum"] = job["stratum"]
            item["split"] = job["split"]
            item["far_bin"] = job["far_bin"]
            item["edge_score"] = job["edge_score"]
        enriched.append(item)

    enriched.sort(key=lambda r: (r.get("stratum", ""), int(r["seed"])))
    done_seeds = {int(r["seed"]) for r in enriched}
    missing = [j["scene_seed"] for j in schedule["jobs"] if j["scene_seed"] not in done_seeds]

    overall = _group_metrics(enriched)
    by_stratum = {
        st: _group_metrics([r for r in enriched if r.get("stratum") == st])
        for st in ("far_placement", "edge_pose")
    }

    # Recommend failed + borderline RL_TRAIN seeds sorted by ascending reward for M2.
    m2_candidates = sorted(
        [
            r
            for r in enriched
            if (not r["native_success"] or r["outcome_class"] == "borderline_success")
            and r.get("split") == "RL_TRAIN"
        ],
        key=lambda r: (bool(r["native_success"]), float(r["total_reward"]), int(r["seed"])),
    )
    target_failures = overall.get("far_x_undershoot_count", 0) + overall.get(
        "pre_approach_collision_count", 0
    )
    gate_proceed = bool(
        len(missing) == 0
        and overall.get("success_rate", 1.0) < 0.95
        and (len(enriched) - overall.get("success_count", 0) + overall.get("borderline_success_count", 0))
        >= 1
    )

    return dict(
        stage="M1_BASELINE",
        split=schedule["split"],
        schedule_sha256=schedule["schedule_sha256"],
        subset_sha256=schedule["subset_sha256"],
        total_planned=len(schedule["jobs"]),
        completed=len(enriched),
        missing_seeds=missing,
        overall=overall,
        by_stratum=by_stratum,
        m2_candidate_seeds=[int(r["seed"]) for r in m2_candidates],
        gate=dict(
            complete=len(missing) == 0,
            proceed_to_m2=gate_proceed,
            target_mode_failures=target_failures,
        ),
        per_seed=[
            dict(
                seed=int(r["seed"]),
                stratum=r.get("stratum"),
                native_success=bool(r["native_success"]),
                outcome_class=r["outcome_class"],
                total_reward=float(r["total_reward"]),
                dx_mm=r["dx_mm"],
                dy_mm=r["dy_mm"],
                dz_mm=r["dz_mm"],
                pre_approach_collision=bool(r["pre_approach_collision"]),
                far_x_undershoot=bool(r["far_x_undershoot"]),
                actions=int(r["actions"]),
            )
            for r in enriched
        ],
    )


def render_m1_markdown(summary):
    ov = summary["overall"]
    lines = [
        f"# M1 基线摸底报告（{summary['split']}）",
        "",
        f"- 计划场次：`{summary['total_planned']}`，已完成：`{summary['completed']}`，缺失：`{len(summary['missing_seeds'])}`",
        f"- `subset_sha256`: `{summary['subset_sha256']}`",
        f"- `schedule_sha256`: `{summary['schedule_sha256']}`",
    ]
    if ov.get("n", 0) > 0:
        rs = ov["reward_stats"]
        lines.extend(
            [
                "",
                "## 总体指标",
                "",
                f"- 官方成功率：**{ov['success_count']}/{ov['n']} ({ov['success_rate']*100:.1f}%)**",
                f"- `far_x_undershoot` 占比：**{ov['far_x_undershoot_count']}/{ov['n']} ({ov['far_x_undershoot_rate']*100:.1f}%)**",
                f"- `pre_approach_collision` 占比：**{ov['pre_approach_collision_count']}/{ov['n']} ({ov['pre_approach_collision_rate']*100:.1f}%)**",
                f"- `borderline_success` 占比：**{ov['borderline_success_count']}/{ov['n']} ({ov['borderline_success_rate']*100:.1f}%)**",
                f"- 奖励分布（Min / P25 / P50 / Mean / P75 / Max）：`{rs['min']} / {rs['p25']} / {rs['p50']} / {rs['mean']} / {rs['p75']} / {rs['max']}`",
                f"- 推荐进入 M2 种子（{len(summary['m2_candidate_seeds'])} 个）：`{summary['m2_candidate_seeds']}`",
                "",
                "## 分层统计",
                "",
                "|分层|场次|成功率|`far_x_undershoot`|`pre_approach_collision`|`borderline`|平均奖励|",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name in ("far_placement", "edge_pose"):
            st = summary["by_stratum"].get(name, {})
            if st.get("n", 0):
                lines.append(
                    f"|`{name}`|{st['n']}|{st['success_count']}/{st['n']} ({st['success_rate']*100:.1f}%)|"
                    f"{st['far_x_undershoot_count']}|{st['pre_approach_collision_count']}|"
                    f"{st['borderline_success_count']}|{st['reward_stats']['mean']:.4f}|"
                )
        lines.extend(
            [
                "",
                "## 逐场明细",
                "",
                "|seed|分层|成功|归因类别|总奖励|dx(mm)|dy(mm)|dz(mm)|预接近碰撞|步数|",
                "|---:|---|:---:|---|---:|---:|---:|---:|:---:|---:|",
            ]
        )
        for row in summary["per_seed"]:
            lines.append(
                f"|{row['seed']}|`{row['stratum']}`|{'Y' if row['native_success'] else 'N'}|"
                f"`{row['outcome_class']}`|{row['total_reward']:.4f}|{row['dx_mm']:.1f}|"
                f"{row['dy_mm']:.1f}|{row['dz_mm']:.1f}|"
                f"{'Y' if row['pre_approach_collision'] else 'N'}|{row['actions']}|"
            )
    return "\n".join(lines) + "\n"


def _write_jsonl(path, records):
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    tmp.replace(path)


def run_m1(
    output_root,
    *,
    split="RL_TRAIN",
    subset_path=DEFAULT_SUBSET,
    runner=None,
    resume=True,
    max_episodes=None,
    runtime_root=None,
    pace_dir=None,
    port=52060,
    timeout_s=420,
):
    """Execute or resume M1 baseline evaluation and write summary + markdown report."""
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    schedule = build_m1_schedule(split=split, subset_path=subset_path)
    save(out_root / "m1_schedule.json", schedule)

    completed = load_completed_m1(out_root, schedule) if resume else {}
    executed_this_call = 0

    for job in schedule["jobs"]:
        job_id = job["job_id"]
        if job_id in completed:
            continue
        if max_episodes is not None and executed_this_call >= max_episodes:
            break

        job_dir = out_root / "episodes" / job_id
        if job_dir.exists():
            # Remove incomplete leftover from a previously interrupted run before retrying.
            shutil.rmtree(job_dir)
        job_dir.mkdir(parents=True)
        native_out = job_dir / "native" / f"seed-{job['scene_seed']}"
        t0 = time.monotonic()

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
        rec["stratum"] = job["stratum"]
        rec["split"] = job["split"]
        save(job_dir / "reward_record.json", rec)
        marker = dict(
            status="completed",
            job_id=job_id,
            scene_seed=job["scene_seed"],
            schedule_sha256=schedule["schedule_sha256"],
            total_reward=rec["total_reward"],
            outcome_class=rec["outcome_class"],
            completed_utc=time.time(),
        )
        tmp = job_dir / "done.tmp"
        save(tmp, marker)
        tmp.replace(_done_marker(job_dir))
        completed[job_id] = rec
        executed_this_call += 1

    ordered = [completed[j["job_id"]] for j in schedule["jobs"] if j["job_id"] in completed]
    summary = summarize_m1(ordered, schedule)
    _write_jsonl(out_root / "m1_records.jsonl", ordered)
    save(out_root / "m1_summary.json", summary)
    (out_root / "m1_report.md").write_text(render_m1_markdown(summary))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--split", choices=VALID_SPLITS, default="RL_TRAIN")
    parser.add_argument("--subset", type=Path, default=DEFAULT_SUBSET)
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--pace-dir", type=Path)
    parser.add_argument("--port", type=int, default=52060)
    parser.add_argument("--timeout-s", type=int, default=420)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Write m1_schedule.json only")
    args = parser.parse_args(argv)

    if args.dry_run:
        args.output_root.mkdir(parents=True, exist_ok=True)
        sched = build_m1_schedule(split=args.split, subset_path=args.subset)
        save(args.output_root / "m1_schedule.json", sched)
        print("DRY_RUN:", args.output_root / "m1_schedule.json", "jobs:", len(sched["jobs"]))
        return

    summary = run_m1(
        args.output_root,
        split=args.split,
        subset_path=args.subset,
        resume=not args.no_resume,
        max_episodes=args.max_episodes,
        runtime_root=args.runtime_root,
        pace_dir=args.pace_dir,
        port=args.port,
        timeout_s=args.timeout_s,
    )
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

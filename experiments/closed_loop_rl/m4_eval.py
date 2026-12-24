"""M4 read-only paired evaluation runner for RL_VAL (20 unseen hard seeds) and L (10 regression seeds)."""

from __future__ import annotations

import argparse
import json
import math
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
from experiments.transfer_events.common import IDENTITY, ROOT, digest, read, require, save, sha
from experiments.transfer_events.plan import SEEDS

EVAL_SPLITS = ("RL_VAL", "L")


def _atomic_save(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    save(tmp, obj)
    tmp.replace(path)


def _atomic_write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _write_jsonl(path: Path, records: list[dict]):
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    tmp.replace(path)


def _weights_provenance(weights_tag: str, weights_dir: str | Path | None = None) -> dict:
    info = dict(
        weights_tag=str(weights_tag),
        weights_dir=None if weights_dir is None else str(weights_dir),
        index_sha256=None,
        export_sha256=None,
    )
    if weights_dir is not None:
        wdir = Path(weights_dir)
        idx_path = wdir / "ema.safetensors.index.json"
        if idx_path.is_file():
            info["index_sha256"] = sha(idx_path)
        exp_path = wdir / "m3_export_manifest.json"
        if exp_path.is_file():
            info["export_sha256"] = read(exp_path).get("export_sha256")
    return info


def build_m4_schedule(
    split: str = "RL_VAL",
    *,
    weights_tag: str = "ema2000",
    weights_dir: str | Path | None = None,
    subset_path: str | Path = DEFAULT_SUBSET,
    chunk_k: int = 15,
    max_actions: int = 600,
    policy_seed: int = BASELINE_POLICY_SEED,
) -> dict:
    """Build deterministic M4 evaluation schedule strictly for RL_VAL (20) or L (10)."""
    require(split in EVAL_SPLITS, f"M4 evaluation only permits {EVAL_SPLITS}, got {split}")
    verify_hard_subset(subset_path)
    subset = read(subset_path)

    jobs = []
    if split == "RL_VAL":
        records = [r for r in subset["records"] if r["split"] == "RL_VAL"]
        require(len(records) == 20, f"expected 20 RL_VAL seeds, got {len(records)}")
        for ordinal, rec in enumerate(records):
            seed = int(rec["seed"])
            jobs.append(
                dict(
                    ordinal=ordinal,
                    job_id=f"m4-rl_val-seed-{seed}",
                    scene_seed=seed,
                    split="RL_VAL",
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
    else:
        for ordinal, seed in enumerate(SEEDS["L"]):
            jobs.append(
                dict(
                    ordinal=ordinal,
                    job_id=f"m4-l-seed-{seed}",
                    scene_seed=int(seed),
                    split="L",
                    stratum="L_regression",
                    far_bin=None,
                    tgt_x=None,
                    edge_score=None,
                    policy_seed=int(policy_seed),
                    rollout_index=0,
                    action_noise_std=0.0,
                    chunk_k=int(chunk_k),
                    max_actions=int(max_actions),
                )
            )

    payload = dict(
        stage="M4_EVAL",
        split=split,
        subset_sha256=subset["manifest_sha256"],
        weights=_weights_provenance(weights_tag, weights_dir),
        base_identity=dict(
            base_revision=IDENTITY["base_revision"],
            norm_sha256=IDENTITY["norm_sha256"],
            denoise_steps=IDENTITY["denoise_steps"],
        ),
        jobs=jobs,
    )
    payload["schedule_sha256"] = digest(payload)
    return payload


def _done_marker(job_dir: Path) -> Path:
    return job_dir / "done.json"


def _failed_marker(job_dir: Path) -> Path:
    return job_dir / "failed.json"


def load_completed_m4(output_root: str | Path, schedule: dict) -> dict[str, dict]:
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
        "0.0",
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


def _group_metrics(records: list[dict]) -> dict:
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
    clean = sum(r["outcome_class"] == "clean_success" for r in records)
    counts = dict(sorted(Counter(r["outcome_class"] for r in records).items()))
    return dict(
        n=n,
        success_count=succ,
        success_rate=round(succ / n, 4),
        clean_success_count=clean,
        borderline_success_count=border,
        grasp_rate=round(grasp / n, 4),
        transfer_rate=round(xfer / n, 4),
        far_x_undershoot_count=far_us,
        pre_approach_collision_count=pre_col,
        outcome_counts=counts,
        mean_reward=round(float(np.mean(rewards)), 4),
        median_reward=round(float(np.median(rewards)), 4),
        dx_mm_mean=round(float(np.mean([r["dx_mm"] for r in records])), 2),
        xy_mm_mean=round(float(np.mean([r["xy_mm"] for r in records])), 2),
    )


def summarize_m4(records: list[dict], schedule: dict, *, failed_jobs: list[dict] | None = None) -> dict:
    job_by_seed = {j["scene_seed"]: j for j in schedule["jobs"]}
    enriched = []
    for rec in records:
        job = job_by_seed.get(int(rec["seed"]))
        item = dict(rec)
        if job:
            item["stratum"] = job["stratum"]
            item["split"] = job["split"]
        enriched.append(item)
    enriched.sort(key=lambda r: (r.get("stratum", ""), int(r["seed"])))
    done_seeds = {int(r["seed"]) for r in enriched}
    missing = [j["scene_seed"] for j in schedule["jobs"] if j["scene_seed"] not in done_seeds]
    strata = sorted({j["stratum"] for j in schedule["jobs"]})
    by_stratum = {st: _group_metrics([r for r in enriched if r.get("stratum") == st]) for st in strata}
    failed_list = list(failed_jobs or [])

    return dict(
        stage="M4_EVAL",
        split=schedule["split"],
        weights=schedule["weights"],
        schedule_sha256=schedule["schedule_sha256"],
        subset_sha256=schedule["subset_sha256"],
        total_planned=len(schedule["jobs"]),
        completed=len(enriched),
        failed_rollouts=len(failed_list),
        failed_jobs=failed_list,
        missing_seeds=missing,
        complete=len(missing) == 0,
        overall=_group_metrics(enriched),
        by_stratum=by_stratum,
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


def render_m4_markdown(summary: dict) -> str:
    ov = summary["overall"]
    lines = [
        f"# M4 盲测评测报告（`{summary['split']}` · `{summary['weights']['weights_tag']}`）",
        "",
        f"- 计划场次：`{summary['total_planned']}`，已完成：`{summary['completed']}`，异常/超时：`{summary['failed_rollouts']}`，缺失：`{len(summary['missing_seeds'])}`",
        f"- `weights_tag`: `{summary['weights']['weights_tag']}` | `export_sha256`: `{summary['weights'].get('export_sha256')}`",
    ]
    if ov.get("n", 0) > 0:
        lines.extend(
            [
                f"- 官方成功率：**{ov['success_count']}/{ov['n']} ({ov['success_rate']*100:.1f}%)**（`clean={ov['clean_success_count']}`, `borderline={ov['borderline_success_count']}`）",
                f"- 双靶心失败：`pre_approach_collision={ov['pre_approach_collision_count']}`，`far_x_undershoot={ov['far_x_undershoot_count']}`",
                f"- 平均奖励：`{ov['mean_reward']:.4f}`（中位数 `{ov['median_reward']:.4f}`）",
                "",
                "|seed|分层|成功|归因类别|总奖励|dx(mm)|dy(mm)|dz(mm)|步数|",
                "|---:|---|:---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in summary["per_seed"]:
            lines.append(
                f"|{row['seed']}|`{row['stratum']}`|{'Y' if row['native_success'] else 'N'}|"
                f"`{row['outcome_class']}`|{row['total_reward']:.4f}|{row['dx_mm']:.1f}|"
                f"{row['dy_mm']:.1f}|{row['dz_mm']:.1f}|{row['actions']}|"
            )
    return "\n".join(lines) + "\n"


def run_m4(
    output_root: str | Path,
    *,
    split: str = "RL_VAL",
    weights_tag: str = "ema2000",
    weights_dir: str | Path | None = None,
    subset_path: str | Path = DEFAULT_SUBSET,
    runner=None,
    resume: bool = True,
    max_episodes: int | None = None,
    runtime_root: str | Path | None = None,
    pace_dir: str | Path | None = None,
    port: int = 52060,
    timeout_s: int = 420,
    stop_on_error: bool = False,
    on_job_end=None,
) -> dict:
    """Execute or resume M4 blind evaluation on RL_VAL (20) or L (10)."""
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    schedule = build_m4_schedule(
        split=split,
        weights_tag=weights_tag,
        weights_dir=weights_dir,
        subset_path=subset_path,
    )
    _atomic_save(out_root / "m4_schedule.json", schedule)

    completed = load_completed_m4(out_root, schedule) if resume else {}
    failed_jobs = []
    attempted_this_call = 0

    def _flush():
        ordered = [completed[j["job_id"]] for j in schedule["jobs"] if j["job_id"] in completed]
        summary = summarize_m4(ordered, schedule, failed_jobs=failed_jobs)
        _write_jsonl(out_root / "m4_records.jsonl", ordered)
        _atomic_save(out_root / "m4_summary.json", summary)
        _atomic_write_text(out_root / "m4_report.md", render_m4_markdown(summary))
        return summary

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
                rec["stratum"] = job["stratum"]
                rec["split"] = job["split"]
                rec["weights_tag"] = weights_tag
                _atomic_save(job_dir / "reward_record.json", rec)
                marker = dict(
                    status="completed",
                    job_id=job_id,
                    scene_seed=job["scene_seed"],
                    schedule_sha256=schedule["schedule_sha256"],
                    weights_tag=weights_tag,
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
                    wall_seconds=round(time.monotonic() - t0, 3),
                    error_type=type(exc).__name__,
                    error_message=str(exc)[:500],
                    failed_utc=time.time(),
                )
                _atomic_save(_failed_marker(job_dir), fail_entry)
                failed_jobs.append(fail_entry)
                print(f"[M4 WARNING] {job_id} {status}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                if stop_on_error:
                    raise

            attempted_this_call += 1
            if on_job_end is not None:
                if on_job_end(job, rec, fail_entry, _flush) is False:
                    break
    finally:
        summary = _flush()
    return summary


def mcnemar_exact_test(rescued_b: int, regressed_c: int) -> dict:
    """Exact binomial McNemar test for paired binary outcomes (b=0->1, c=1->0)."""
    require(rescued_b >= 0 and regressed_c >= 0, "counts must be non-negative")
    n = rescued_b + regressed_c
    if n == 0:
        return dict(n_discordant=0, b_rescued=0, c_regressed=0, p_two_sided=1.0, p_one_sided_improve=1.0)
    k_min = min(rescued_b, regressed_c)
    p_tail = sum(math.comb(n, k) for k in range(k_min + 1)) * (0.5**n)
    p_two_sided = min(1.0, 2.0 * p_tail)
    p_one_sided_improve = sum(math.comb(n, k) for k in range(rescued_b, n + 1)) * (0.5**n)
    return dict(
        n_discordant=n,
        b_rescued=rescued_b,
        c_regressed=regressed_c,
        p_two_sided=round(p_two_sided, 6),
        p_one_sided_improve=round(p_one_sided_improve, 6),
    )


def _load_eval_records(src) -> tuple[list[dict], str]:
    if isinstance(src, (str, Path)):
        p = Path(src)
        if p.is_dir():
            summary = read(p / "m4_summary.json")
            tag = summary["weights"]["weights_tag"]
            recs = [json.loads(l) for l in (p / "m4_records.jsonl").read_text().splitlines() if l.strip()]
            return recs, tag
        if p.suffix == ".jsonl":
            recs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
            tag = recs[0].get("weights_tag", p.stem) if recs else p.stem
            return recs, tag
        data = read(p)
        if isinstance(data, dict) and "per_seed" in data:
            return data["per_seed"], data.get("weights", {}).get("weights_tag", p.stem)
        raise ValueError(f"Unsupported eval records format: {p}")
    recs = list(src)
    tag = recs[0].get("weights_tag", "model") if recs else "model"
    return recs, tag


def compare_m4_runs(
    baseline_src,
    candidate_src,
    *,
    baseline_label: str | None = None,
    candidate_label: str | None = None,
    output_dir: str | Path | None = None,
) -> dict:
    """Strictly paired comparison between two M4 evaluations on identical seeds."""
    base_recs, base_tag = _load_eval_records(baseline_src)
    cand_recs, cand_tag = _load_eval_records(candidate_src)
    b_label = baseline_label or base_tag
    c_label = candidate_label or cand_tag

    b_by_seed = {int(r["seed"]): r for r in base_recs}
    c_by_seed = {int(r["seed"]): r for r in cand_recs}
    require(len(b_by_seed) > 0 and set(b_by_seed) == set(c_by_seed), "Paired comparison requires identical seed sets")

    seeds = sorted(b_by_seed)
    n = len(seeds)
    rescued, regressed, both_ok, both_fail = [], [], [], []
    per_seed = []

    for s in seeds:
        b, c = b_by_seed[s], c_by_seed[s]
        b_ok, c_ok = bool(b["native_success"]), bool(c["native_success"])
        if not b_ok and c_ok:
            status = "rescued"
            rescued.append(s)
        elif b_ok and not c_ok:
            status = "regressed"
            regressed.append(s)
        elif b_ok and c_ok:
            status = "both_success"
            both_ok.append(s)
        else:
            status = "both_fail"
            both_fail.append(s)
        per_seed.append(
            dict(
                seed=s,
                stratum=b.get("stratum") or c.get("stratum"),
                status=status,
                baseline_success=b_ok,
                candidate_success=c_ok,
                baseline_outcome=b["outcome_class"],
                candidate_outcome=c["outcome_class"],
                baseline_reward=round(float(b["total_reward"]), 4),
                candidate_reward=round(float(c["total_reward"]), 4),
                reward_delta=round(float(c["total_reward"]) - float(b["total_reward"]), 4),
            )
        )

    b_succ = sum(bool(b_by_seed[s]["native_success"]) for s in seeds)
    c_succ = sum(bool(c_by_seed[s]["native_success"]) for s in seeds)
    b_col = sum(bool(b_by_seed[s]["pre_approach_collision"]) for s in seeds)
    c_col = sum(bool(c_by_seed[s]["pre_approach_collision"]) for s in seeds)
    b_far = sum(bool(b_by_seed[s]["far_x_undershoot"]) for s in seeds)
    c_far = sum(bool(c_by_seed[s]["far_x_undershoot"]) for s in seeds)
    b_rew = float(np.mean([float(b_by_seed[s]["total_reward"]) for s in seeds]))
    c_rew = float(np.mean([float(c_by_seed[s]["total_reward"]) for s in seeds]))

    mcnemar = mcnemar_exact_test(len(rescued), len(regressed))
    delta_pp = round((c_succ - b_succ) / n * 100.0, 2)

    report = dict(
        baseline_label=b_label,
        candidate_label=c_label,
        n_seeds=n,
        baseline_success_count=b_succ,
        candidate_success_count=c_succ,
        baseline_success_rate=round(b_succ / n, 4),
        candidate_success_rate=round(c_succ / n, 4),
        success_delta_pp=delta_pp,
        rescued_count=len(rescued),
        regressed_count=len(regressed),
        both_success_count=len(both_ok),
        both_fail_count=len(both_fail),
        rescued_seeds=rescued,
        regressed_seeds=regressed,
        dual_target=dict(
            pre_approach_collision=dict(baseline=b_col, candidate=c_col, delta=c_col - b_col),
            far_x_undershoot=dict(baseline=b_far, candidate=c_far, delta=c_far - b_far),
        ),
        mean_reward=dict(
            baseline=round(b_rew, 4),
            candidate=round(c_rew, 4),
            delta=round(c_rew - b_rew, 4),
        ),
        mcnemar=mcnemar,
        gate_plus_15pp=delta_pp >= 15.0,
        per_seed=per_seed,
    )

    if output_dir is not None:
        out_dir = Path(output_dir)
        _atomic_save(out_dir / "m4_comparison.json", report)
        lines = [
            f"# M4 配对评测对比报告（`{b_label}` vs `{c_label}`）",
            "",
            f"- 配对种子数：`{n}`",
            f"- 官方成功率：**`{b_succ}/{n} ({b_succ/n*100:.1f}%)` → `{c_succ}/{n} ({c_succ/n*100:.1f}%)`**（净变化：**`{delta_pp:+.1f} pp`**）",
            f"- 逐种子翻转：`rescued={len(rescued)}` (`{rescued}`)，`regressed={len(regressed)}` (`{regressed}`)，`both_success={len(both_ok)}`，`both_fail={len(both_fail)}`",
            f"- 双靶心失败变化：`pre_approach_collision`: `{b_col} → {c_col}`（`{c_col - b_col:+d}`）；`far_x_undershoot`: `{b_far} → {c_far}`（`{c_far - b_far:+d}`）",
            f"- 平均奖励：`{b_rew:.4f} → {c_rew:.4f}`（`{c_rew - b_rew:+.4f}`）",
            f"- McNemar 精确检验：双侧 `p = {mcnemar['p_two_sided']}`，单侧提升 `p = {mcnemar['p_one_sided_improve']}`",
            "",
            "|seed|分层|变化|基线归因|候选归因|基线奖励|候选奖励|ΔR|",
            "|---:|---|---|---|---|---:|---:|---:|",
        ]
        for row in per_seed:
            lines.append(
                f"|{row['seed']}|`{row['stratum']}`|`{row['status']}`|`{row['baseline_outcome']}`|"
                f"`{row['candidate_outcome']}`|{row['baseline_reward']:.4f}|{row['candidate_reward']:.4f}|{row['reward_delta']:+.4f}|"
            )
        _atomic_write_text(out_dir / "m4_comparison.md", "\n".join(lines) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run M4 blind evaluation on RL_VAL or L")
    p_run.add_argument("--output-root", required=True, type=Path)
    p_run.add_argument("--split", choices=EVAL_SPLITS, default="RL_VAL")
    p_run.add_argument("--weights-tag", default="ema2000")
    p_run.add_argument("--weights-dir", type=Path, default=None)
    p_run.add_argument("--subset", type=Path, default=DEFAULT_SUBSET)
    p_run.add_argument("--runtime-root", type=Path)
    p_run.add_argument("--pace-dir", type=Path)
    p_run.add_argument("--port", type=int, default=52060)
    p_run.add_argument("--timeout-s", type=int, default=420)
    p_run.add_argument("--max-episodes", type=int, default=None)
    p_run.add_argument("--no-resume", action="store_true")
    p_run.add_argument("--dry-run", action="store_true")

    p_cmp = sub.add_parser("compare", help="Compare two M4 evaluation runs with exact McNemar test")
    p_cmp.add_argument("--baseline", required=True, type=Path)
    p_cmp.add_argument("--candidate", required=True, type=Path)
    p_cmp.add_argument("--output-dir", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "run":
        if args.dry_run:
            sched = build_m4_schedule(
                split=args.split,
                weights_tag=args.weights_tag,
                weights_dir=args.weights_dir,
                subset_path=args.subset,
            )
            args.output_root.mkdir(parents=True, exist_ok=True)
            _atomic_save(args.output_root / "m4_schedule.json", sched)
            print("DRY_RUN:", args.output_root / "m4_schedule.json", "jobs:", len(sched["jobs"]))
            return
        res = run_m4(
            args.output_root,
            split=args.split,
            weights_tag=args.weights_tag,
            weights_dir=args.weights_dir,
            subset_path=args.subset,
            resume=not args.no_resume,
            max_episodes=args.max_episodes,
            runtime_root=args.runtime_root,
            pace_dir=args.pace_dir,
            port=args.port,
            timeout_s=args.timeout_s,
        )
        print(json.dumps(res["overall"], ensure_ascii=False, indent=2))
    else:
        res = compare_m4_runs(args.baseline, args.candidate, output_dir=args.output_dir)
        print(json.dumps({k: v for k, v in res.items() if k != "per_seed"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

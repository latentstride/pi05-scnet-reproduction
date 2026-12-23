"""Read-only diagnostics for L-stage F15 real predictions (query-*.npz & physics.jsonl).

Audits the five pending items from v1.1.0-rc.2 without re-running inference or modifying
any detector thresholds:
1. Left-gripper steady closed jitter & low-frequency drift vs DEADBAND (0.0005).
2. Right-gripper 0.05 crossing drops & near-threshold (+/-0.0005) crash-band residence.
3. Inter-query channel residuals |state_{q+1} - actions_q[k-1]| vs (2e-3 arm, 1e-4 grip)
   and state_mismatch rates.
4. Offline shadow comparison of strict / stable / slow3 / C on real query-*.npz.
5. Handover span (r - c), Late overlap/inversion rates, and (c, r) alignment against
   physics.jsonl contacts and realized executed events.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.transfer_events.common import read, require, save
from experiments.transfer_events.observations import History, Observation, commit_execution
from experiments.transfer_events.plan import SEEDS
from experiments.transfer_events.policies import (
    ARM_INDICES,
    BANDS,
    CROSS_BLOCK_ARM_ATOL,
    CROSS_BLOCK_GRIPPER_ATOL,
    GRIPPER_INDICES,
    _detect,
    detect,
)
from experiments.transfer_events.summarize_pairs import realized

SHADOW_DETECTORS = ("strict", "stable", "slow3", "C")
DEADBAND = BANDS["stable"]


def percentiles(values):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return dict(count=0, min=None, p50=None, p95=None, p99=None, max=None, mean=None)
    p50, p95, p99 = np.percentile(arr, [50, 95, 99])
    return dict(
        count=int(len(arr)),
        min=float(np.min(arr)),
        p50=float(p50),
        p95=float(p95),
        p99=float(p99),
        max=float(np.max(arr)),
        mean=float(np.mean(arr)),
    )


def _fmt(val, digits=6):
    if val is None:
        return "—"
    return f"{val:.{digits}f}"


def _pct(num, den):
    return f"{100 * num / den:.1f}%" if den else "—"


def discover_episodes(run_root):
    """Find finished F15 native episode directories under run_root (skipping probes)."""
    root = Path(run_root)
    candidates = []
    seen_native = set()
    for comp_path in sorted(root.rglob("complete.json")):
        native_dir = comp_path.parent
        if native_dir in seen_native:
            continue
        if not (native_dir / "predictions").is_dir() or not (native_dir / "decisions.jsonl").is_file():
            continue
        comp = read(comp_path)
        if comp.get("status") != "finished":
            continue
        seen_native.add(native_dir)
        ep_root = native_dir.parent.parent if native_dir.parent.name == "native" else native_dir
        cfg_path = ep_root / "config.json"
        attempt = read(cfg_path).get("attempt", 1) if cfg_path.is_file() else 1
        candidates.append(
            dict(
                seed=int(comp["seed"]),
                attempt=int(attempt),
                episode_root=ep_root,
                native_dir=native_dir,
            )
        )
    # Keep earliest valid attempt per seed (matches summarize_pairs.py convention).
    chosen = {}
    for item in sorted(candidates, key=lambda x: (x["seed"], x["attempt"], str(x["native_dir"]))):
        chosen.setdefault(item["seed"], item)
    order = {s: i for i, s in enumerate(SEEDS["L"])}
    return sorted(chosen.values(), key=lambda x: (order.get(x["seed"], 999), x["seed"]))


def parse_physics_events(physics_path, dt):
    """Extract physical grasp, right bilateral contact, left release, and transfer actions."""
    both = [0, 0]
    solo = 0
    left_held = False
    left_grasp_action = None
    right_bilateral_action = None
    left_release_action = None
    transfer_confirmed_action = None
    with Path(physics_path).open() as f:
        for line in f:
            frame = json.loads(line)
            act = frame.get("action_index")
            if act is None:
                continue
            bilateral = frame["bilateral"]
            support = frame["support_contact"]
            lift = frame["lift_mm"]
            for i in (0, 1):
                both[i] = both[i] + 1 if bilateral[i] else 0
                if both[i] * dt >= 0.2 and not support and lift >= 30:
                    if i == 0 and not left_held:
                        left_held = True
                        left_grasp_action = act
            if bilateral[1] and (left_held or left_grasp_action is None) and right_bilateral_action is None:
                right_bilateral_action = act
            any_left_contact = any(c.get("role") and c["role"][0] == "left" for c in frame["contacts"])
            if right_bilateral_action is not None and not any_left_contact and left_release_action is None:
                left_release_action = act
            solo = solo + 1 if left_held and bilateral[1] and not any_left_contact and not support else 0
            if solo * dt >= 0.2 and transfer_confirmed_action is None:
                transfer_confirmed_action = act
    return dict(
        left_grasp_action=left_grasp_action,
        right_bilateral_action=right_bilateral_action,
        left_release_action=left_release_action,
        transfer_confirmed_action=transfer_confirmed_action,
    )


def _run_detector(state, actions, history, limit, detector):
    if detector == "C":
        return _detect(state, actions, history, limit, band=0.0, third=True)
    return detect(state, actions, history, limit, detector)


def _lag1_autocorr(pairs):
    if len(pairs) < 2:
        return None
    a = np.asarray([p[0] for p in pairs], dtype=float)
    b = np.asarray([p[1] for p in pairs], dtype=float)
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def audit_l_stage(run_root):
    episodes = discover_episodes(run_root)
    require(bool(episodes), f"no finished episodes found under {run_root}")

    # Accumulators across all episodes
    left_adj_diffs = []
    left_seg_ranges = []
    left_runmin_excursions = []
    left_diff_pairs = []

    right_single_drops = []
    right_two_row_drops = []
    right_crossings_total = 0
    right_shallow_le_5e4 = 0
    right_near_le_2e3 = 0
    right_reopened_after = 0
    right_rows_total = 0
    right_rows_crash_5e4 = 0
    right_rows_near_2e3 = 0

    arm_residuals = []
    grip_residuals = []
    left_grip_residuals = []
    right_grip_residuals = []
    cross_block_candidates = 0

    shadow = {
        d: dict(
            queries=0,
            episodes_with_opp=set(),
            opportunities=0,
            cross_block_opportunities=0,
            state_mismatches=0,
            reasons=Counter(),
            first_opportunity={},
            spans=[],
            late_eq_early=0,
            late_eq_mid=0,
            late_lt_mid=0,
            all_three_eq=0,
        )
        for d in SHADOW_DETECTORS
    }
    transitions_vs_strict = {d: Counter() for d in SHADOW_DETECTORS if d != "strict"}
    stable_alignments = []
    per_seed = []

    for ep in episodes:
        seed = ep["seed"]
        native_dir = ep["native_dir"]
        setup = read(native_dir / "setup.json")
        comp = read(native_dir / "complete.json")
        decisions = [
            json.loads(line)
            for line in (native_dir / "decisions.jsonl").read_text().splitlines()
            if line.strip()
        ]
        phys_events = parse_physics_events(native_dir / "physics.jsonl", setup["dt"])

        histories = {d: History() for d in SHADOW_DETECTORS}
        commands = [np.asarray(setup["initial_drive"], dtype=float)]
        query_starts = []
        prev_last_cmd = None
        seed_stable_opps = []

        for i, dec in enumerate(decisions):
            npz_path = native_dir / "predictions" / f"query-{i:03d}.npz"
            with np.load(npz_path, allow_pickle=False) as data:
                state = np.asarray(data["state"], dtype=float)
                actions = np.asarray(data["actions"], dtype=float)
            k_exec = int(dec["k_executed"])
            action_start = int(dec.get("action_start", len(commands) - 1))
            remaining = max(1, 600 - action_start)
            limit = min(15, remaining)
            query_starts.append(action_start)

            # 3. Inter-query residuals against previous executed target
            if prev_last_cmd is not None:
                diff = np.abs(state - prev_last_cmd)
                arm_residuals.append(float(np.max(diff[list(ARM_INDICES)])))
                grip_residuals.append(float(np.max(diff[list(GRIPPER_INDICES)])))
                left_grip_residuals.append(float(diff[6]))
                right_grip_residuals.append(float(diff[13]))
                if state[13] <= 0.05:
                    cross_block_candidates += 1

            seq = np.vstack([state, actions[:limit]])
            left = seq[:, 6]
            right = seq[:, 13]

            # 1. Left-gripper steady closed jitter & low-frequency drift
            closed = left <= 0.05
            run = []
            for idx in range(len(left)):
                if closed[idx]:
                    if run and abs(left[idx] - run[-1]) >= 0.01:
                        if len(run) >= 3:
                            arr = np.asarray(run, dtype=float)
                            left_seg_ranges.append(float(arr.max() - arr.min()))
                            left_runmin_excursions.append(float(np.max(arr - np.minimum.accumulate(arr))))
                            darr = np.diff(arr)
                            left_diff_pairs.extend(zip(darr[:-1], darr[1:]))
                        run = [left[idx]]
                    else:
                        if run:
                            left_adj_diffs.append(abs(float(left[idx] - run[-1])))
                        run.append(left[idx])
                else:
                    if len(run) >= 3:
                        arr = np.asarray(run, dtype=float)
                        left_seg_ranges.append(float(arr.max() - arr.min()))
                        left_runmin_excursions.append(float(np.max(arr - np.minimum.accumulate(arr))))
                        darr = np.diff(arr)
                        left_diff_pairs.extend(zip(darr[:-1], darr[1:]))
                    run = []
            if len(run) >= 3:
                arr = np.asarray(run, dtype=float)
                left_seg_ranges.append(float(arr.max() - arr.min()))
                left_runmin_excursions.append(float(np.max(arr - np.minimum.accumulate(arr))))
                darr = np.diff(arr)
                left_diff_pairs.extend(zip(darr[:-1], darr[1:]))

            # 2. Right-gripper 0.05 threshold crossings & crash-band residence
            right_rows_total += len(right)
            right_rows_crash_5e4 += int(np.sum(np.abs(right - 0.05) <= 0.0005))
            right_rows_near_2e3 += int(np.sum(np.abs(right - 0.05) <= 0.002))
            prev_r0 = histories["stable"].tail[0][13] if len(histories["stable"].tail) == 2 else None
            for idx in range(len(right)):
                prev_val = prev_r0 if idx == 0 else right[idx - 1]
                if prev_val is not None and prev_val > 0.05 >= right[idx]:
                    right_crossings_total += 1
                    drop1 = float(prev_val - right[idx])
                    drop2 = float(
                        prev_val - min(right[idx], right[idx + 1])
                        if idx + 1 < len(right)
                        else drop1
                    )
                    right_single_drops.append(drop1)
                    right_two_row_drops.append(drop2)
                    if drop2 <= 0.0005:
                        right_shallow_le_5e4 += 1
                    if drop2 <= 0.002:
                        right_near_le_2e3 += 1
                    if idx + 1 < len(right) and np.any(right[idx + 1 :] > 0.05):
                        right_reopened_after += 1

            # 4. Shadow detector comparison across strict / stable / slow3 / C
            q_results = {}
            for d in SHADOW_DETECTORS:
                reason, events, info = _run_detector(state, actions, histories[d], limit, d)
                q_results[d] = (reason, events, info)
                st = shadow[d]
                st["queries"] += 1
                st["reasons"][reason] += 1
                if reason == "state_mismatch":
                    st["state_mismatches"] += 1
                if reason == "opportunity":
                    st["opportunities"] += 1
                    st["episodes_with_opp"].add(seed)
                    if info.get("cross_block"):
                        st["cross_block_opportunities"] += 1
                    c_ev, r_ev = events["c"], events["r"]
                    pos = info["positions"]
                    st["spans"].append(r_ev - c_ev)
                    st["late_eq_early"] += int(pos["Late"] == pos["Early"])
                    st["late_eq_mid"] += int(pos["Late"] == pos["Mid"])
                    st["late_lt_mid"] += int(pos["Late"] < pos["Mid"])
                    st["all_three_eq"] += int(pos["Early"] == pos["Mid"] == pos["Late"])
                    if seed not in st["first_opportunity"]:
                        st["first_opportunity"][seed] = dict(
                            query_index=i,
                            action_start=action_start,
                            c=c_ev,
                            r=r_ev,
                            span=r_ev - c_ev,
                            cross_block=bool(info.get("cross_block")),
                            positions=pos,
                        )
                    if d == "stable":
                        seed_stable_opps.append(
                            dict(
                                seed=seed,
                                query_index=i,
                                action_start=action_start,
                                c=c_ev,
                                r=r_ev,
                                span=r_ev - c_ev,
                                cross_block=bool(info.get("cross_block")),
                                positions=pos,
                            )
                        )
            strict_opp = q_results["strict"][0] == "opportunity"
            for d in transitions_vs_strict:
                d_opp = q_results[d][0] == "opportunity"
                key = (
                    "both"
                    if strict_opp and d_opp
                    else "gained_over_strict"
                    if d_opp
                    else "lost_vs_strict"
                    if strict_opp
                    else "neither"
                )
                transitions_vs_strict[d][key] += 1

            # Advance command history identically to F15 execution
            exec_rows = actions[:k_exec]
            terminal = i == len(decisions) - 1
            obs = Observation(tuple(state), int(dec["k_requested"]), False, terminal)
            for d in SHADOW_DETECTORS:
                histories[d] = commit_execution(histories[d], exec_rows, obs, k_exec)
            commands.extend(exec_rows)
            prev_last_cmd = exec_rows[-1].copy()

        # 5. Alignment against physics.jsonl and realized executed pairs
        actual_events = realized(commands, query_starts)
        realized_pairs = actual_events["pairs"]
        for opp in seed_stable_opps:
            gc = opp["action_start"] + opp["c"]
            gr = opp["action_start"] + opp["r"]
            gpos = {m: opp["action_start"] + k for m, k in opp["positions"].items()}
            nearest = (
                min(realized_pairs, key=lambda p: abs(p["c"] - gc) + abs(p["r"] - gr))
                if realized_pairs
                else None
            )
            rel_act = phys_events["left_release_action"]
            rb_act = phys_events["right_bilateral_action"]
            stable_alignments.append(
                dict(
                    **opp,
                    global_c=gc,
                    global_r=gr,
                    global_positions=gpos,
                    right_bilateral_action=rb_act,
                    left_release_action=rel_act,
                    c_minus_right_bilateral=(gc - rb_act) if rb_act is not None else None,
                    r_minus_left_release=(gr - rel_act) if rel_act is not None else None,
                    nearest_realized=nearest,
                    c_minus_realized_c=(gc - nearest["c"]) if nearest else None,
                    r_minus_realized_r=(gr - nearest["r"]) if nearest else None,
                    overrun_vs_phys_release={
                        m: (gpos[m] >= rel_act) if rel_act is not None else None for m in gpos
                    },
                    overrun_vs_realized_r={
                        m: (gpos[m] >= nearest["r"]) if nearest else None for m in gpos
                    },
                )
            )

        per_seed.append(
            dict(
                seed=seed,
                success=bool(comp["native_success"]),
                grasped=bool(comp["grasped"]),
                transferred_to_right=bool(comp["transferred_to_right"]),
                actions=int(comp["actions"]),
                queries=int(comp["queries"]),
                realized_pairs=len(realized_pairs),
                stable_opportunities=len(seed_stable_opps),
                physics_events=phys_events,
            )
        )

    # Finalize structured report
    arm_arr = np.asarray(arm_residuals, dtype=float)
    grip_arr = np.asarray(grip_residuals, dtype=float)
    left_adj_arr = np.asarray(left_adj_diffs, dtype=float)
    left_exc_arr = np.asarray(left_runmin_excursions, dtype=float)

    shadow_summary = {}
    for d, st in shadow.items():
        n_opp = st["opportunities"]
        spans = st["spans"]
        shadow_summary[d] = dict(
            queries=st["queries"],
            episodes_with_opportunity=len(st["episodes_with_opp"]),
            opportunity_queries=n_opp,
            cross_block_opportunities=st["cross_block_opportunities"],
            state_mismatches=st["state_mismatches"],
            state_mismatch_rate_on_cross_block=(
                st["state_mismatches"] / cross_block_candidates if cross_block_candidates else None
            ),
            reasons=dict(sorted(st["reasons"].items())),
            first_opportunity_by_seed={str(k): v for k, v in sorted(st["first_opportunity"].items())},
            span_stats=percentiles(spans),
            span_histogram=dict(sorted(Counter(spans).items())),
            span_le_4=sum(x <= 4 for x in spans),
            span_le_6=sum(x <= 6 for x in spans),
            span_ge_9=sum(x >= 9 for x in spans),
            late_eq_early=st["late_eq_early"],
            late_eq_mid=st["late_eq_mid"],
            late_lt_mid=st["late_lt_mid"],
            all_three_eq=st["all_three_eq"],
        )

    overrun_phys = {
        m: sum(a["overrun_vs_phys_release"][m] is True for a in stable_alignments)
        for m in ("Early", "Mid", "Late")
    }
    overrun_real = {
        m: sum(a["overrun_vs_realized_r"][m] is True for a in stable_alignments)
        for m in ("Early", "Mid", "Late")
    }

    return dict(
        run_root=str(Path(run_root).resolve()),
        episodes_count=len(episodes),
        seeds=[ep["seed"] for ep in episodes],
        per_seed=per_seed,
        metric1_left_jitter=dict(
            deadband_ref=DEADBAND,
            adjacent_abs_diff=percentiles(left_adj_diffs),
            adjacent_gt_2e4=int(np.sum(left_adj_arr > 2e-4)) if len(left_adj_arr) else 0,
            adjacent_gt_deadband=int(np.sum(left_adj_arr > DEADBAND)) if len(left_adj_arr) else 0,
            segment_range=percentiles(left_seg_ranges),
            running_min_excursion=percentiles(left_runmin_excursions),
            excursion_gt_deadband=int(np.sum(left_exc_arr > DEADBAND)) if len(left_exc_arr) else 0,
            lag1_autocorr=_lag1_autocorr(left_diff_pairs),
        ),
        metric2_right_threshold=dict(
            rows_checked=right_rows_total,
            rows_in_crash_band_5e4=right_rows_crash_5e4,
            rows_in_near_band_2e3=right_rows_near_2e3,
            crossings_total=right_crossings_total,
            single_step_drop=percentiles(right_single_drops),
            two_row_drop=percentiles(right_two_row_drops),
            shallow_le_5e4=right_shallow_le_5e4,
            near_le_2e3=right_near_le_2e3,
            reopened_after_crossing=right_reopened_after,
        ),
        metric3_inter_query_residuals=dict(
            pairs_total=len(arm_residuals),
            cross_block_candidates=cross_block_candidates,
            arm_atol_ref=CROSS_BLOCK_ARM_ATOL,
            gripper_atol_ref=CROSS_BLOCK_GRIPPER_ATOL,
            arm_max_diff=percentiles(arm_residuals),
            gripper_max_diff=percentiles(grip_residuals),
            left_gripper_diff=percentiles(left_grip_residuals),
            right_gripper_diff=percentiles(right_grip_residuals),
            arm_exceed_counts={
                label: int(np.sum(arm_arr > thresh)) if len(arm_arr) else 0
                for label, thresh in [
                    ("gt_0", 0.0),
                    ("gt_1e-5", 1e-5),
                    ("gt_1e-4", 1e-4),
                    ("gt_1e-3", 1e-3),
                    ("gt_2e-3_atol", CROSS_BLOCK_ARM_ATOL),
                    ("gt_1e-2", 1e-2),
                ]
            },
            gripper_exceed_counts={
                label: int(np.sum(grip_arr > thresh)) if len(grip_arr) else 0
                for label, thresh in [
                    ("gt_0", 0.0),
                    ("gt_1e-5", 1e-5),
                    ("gt_1e-4_atol", CROSS_BLOCK_GRIPPER_ATOL),
                    ("gt_5e-4", 5e-4),
                    ("gt_1e-3", 1e-3),
                ]
            },
            state_mismatch_by_detector={d: shadow[d]["state_mismatches"] for d in SHADOW_DETECTORS},
        ),
        metric4_shadow_detectors=dict(
            by_detector=shadow_summary,
            transitions_vs_strict={d: dict(sorted(c.items())) for d, c in transitions_vs_strict.items()},
        ),
        metric5_span_and_alignment=dict(
            stable_opportunities_total=len(stable_alignments),
            c_minus_right_bilateral=percentiles(
                [a["c_minus_right_bilateral"] for a in stable_alignments if a["c_minus_right_bilateral"] is not None]
            ),
            r_minus_left_release=percentiles(
                [a["r_minus_left_release"] for a in stable_alignments if a["r_minus_left_release"] is not None]
            ),
            c_minus_realized_c=percentiles(
                [a["c_minus_realized_c"] for a in stable_alignments if a["c_minus_realized_c"] is not None]
            ),
            r_minus_realized_r=percentiles(
                [a["r_minus_realized_r"] for a in stable_alignments if a["r_minus_realized_r"] is not None]
            ),
            overrun_vs_phys_release=overrun_phys,
            overrun_vs_realized_r=overrun_real,
            records=stable_alignments,
        ),
    )


def render_markdown(report):
    m1 = report["metric1_left_jitter"]
    m2 = report["metric2_right_threshold"]
    m3 = report["metric3_inter_query_residuals"]
    m4 = report["metric4_shadow_detectors"]
    m5 = report["metric5_span_and_alignment"]
    st_s = m4["by_detector"]["stable"]
    n_opp = st_s["opportunity_queries"]

    lines = [
        "# L 阶段真实预测只读诊断报告",
        "",
        f"- 运行目录：`{report['run_root']}`",
        f"- 覆盖场次：{report['episodes_count']} 场（seeds: `{report['seeds']}`）",
        f"- 总计官方成功：{sum(x['success'] for x in report['per_seed'])}/{report['episodes_count']}，"
        f"抓起：{sum(x['grasped'] for x in report['per_seed'])}/{report['episodes_count']}，"
        f"右手独立接管：{sum(x['transferred_to_right'] for x in report['per_seed'])}/{report['episodes_count']}",
        "",
        "## 逐场概览",
        "",
        "|seed|官方成功|抓起|独立交接|动作数|查询数|实际事件对|`stable` 影子机会|右爪接触行|左手释放行|",
        "|---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["per_seed"]:
        pe = r["physics_events"]
        lines.append(
            f"|{r['seed']}|{'Y' if r['success'] else 'N'}|{'Y' if r['grasped'] else 'N'}|"
            f"{'Y' if r['transferred_to_right'] else 'N'}|{r['actions']}|{r['queries']}|"
            f"{r['realized_pairs']}|{r['stable_opportunities']}|"
            f"{pe['right_bilateral_action'] if pe['right_bilateral_action'] is not None else '—'}|"
            f"{pe['left_release_action'] if pe['left_release_action'] is not None else '—'}|"
        )

    adj = m1["adjacent_abs_diff"]
    exc = m1["running_min_excursion"]
    lines.extend(
        [
            "",
            f"## 1. 左爪闭合稳态抖动与低频漂移（对照 `DEADBAND={m1['deadband_ref']}`）",
            "",
            "|指标|样本数|P50|P95|P99|Max|超阈值计数|",
            "|---|---:|---:|---:|---:|---:|---|",
            f"|相邻抖动 `|Δleft|` |{adj['count']}|{_fmt(adj['p50'])}|{_fmt(adj['p95'])}|{_fmt(adj['p99'])}|{_fmt(adj['max'])}|"
            f"`>2e-4`: {m1['adjacent_gt_2e4']} ({_pct(m1['adjacent_gt_2e4'], adj['count'])}); "
            f"`>5e-4`: {m1['adjacent_gt_deadband']} ({_pct(m1['adjacent_gt_deadband'], adj['count'])})|",
            f"|稳态段累计上偏 `max(x-min_acc)` |{exc['count']}|{_fmt(exc['p50'])}|{_fmt(exc['p95'])}|{_fmt(exc['p99'])}|{_fmt(exc['max'])}|"
            f"`>5e-4`: {m1['excursion_gt_deadband']} ({_pct(m1['excursion_gt_deadband'], exc['count'])})|",
            "",
            f"- 稳态一阶差分自相关 `ρ1`：`{_fmt(m1['lag1_autocorr'], 4)}`",
            "",
            "## 2. 右爪跨越 `0.05` 落差形态与崩溃区检查",
            "",
            f"- 扫描总行数：{m2['rows_checked']}；落入 `0.05 ± 0.0005` 崩溃区行数：**{m2['rows_in_crash_band_5e4']}**（{_pct(m2['rows_in_crash_band_5e4'], m2['rows_checked'])}）；"
            f"落入 `0.05 ± 0.002` 邻域行数：{m2['rows_in_near_band_2e3']}（{_pct(m2['rows_in_near_band_2e3'], m2['rows_checked'])}）",
            f"- 下穿 `0.05` 次数：{m2['crossings_total']}；两行落差 `<=0.0005`（触发 `right_chatter`）：**{m2['shallow_le_5e4']}**；"
            f"`<=0.002`：{m2['near_le_2e3']}；块内复开：{m2['reopened_after_crossing']}",
            f"- 单步落差 P50 / P95 / Max：`{_fmt(m2['single_step_drop']['p50'])}` / `{_fmt(m2['single_step_drop']['p95'])}` / `{_fmt(m2['single_step_drop']['max'])}`；"
            f"两行落差 P50 / Min：`{_fmt(m2['two_row_drop']['p50'])}` / `{_fmt(m2['two_row_drop']['min'])}`",
            "",
            f"## 3. 相邻查询分通道残差与 `state_mismatch`（对照臂 `{m3['arm_atol_ref']}` / 夹爪 `{m3['gripper_atol_ref']}`）",
            "",
            f"- 相邻查询对总数：{m3['pairs_total']}，其中跨块候选（`right[0] <= 0.05`）：**{m3['cross_block_candidates']}**",
            "",
            "|通道|P50|P95|P99|Max|越限计数|",
            "|---|---:|---:|---:|---:|---|",
            f"|臂关节 `0:6, 7:13`|{_fmt(m3['arm_max_diff']['p50'])}|{_fmt(m3['arm_max_diff']['p95'])}|{_fmt(m3['arm_max_diff']['p99'])}|{_fmt(m3['arm_max_diff']['max'])}|"
            f"`>0`: {m3['arm_exceed_counts']['gt_0']}; `>1e-5`: {m3['arm_exceed_counts']['gt_1e-5']}; "
            f"`>1e-3`: {m3['arm_exceed_counts']['gt_1e-3']}; `>2e-3(atol)`: **{m3['arm_exceed_counts']['gt_2e-3_atol']}**; `>1e-2`: {m3['arm_exceed_counts']['gt_1e-2']}|",
            f"|夹爪 `6, 13`|{_fmt(m3['gripper_max_diff']['p50'])}|{_fmt(m3['gripper_max_diff']['p95'])}|{_fmt(m3['gripper_max_diff']['p99'])}|{_fmt(m3['gripper_max_diff']['max'])}|"
            f"`>0`: {m3['gripper_exceed_counts']['gt_0']}; `>1e-5`: {m3['gripper_exceed_counts']['gt_1e-5']}; "
            f"`>1e-4(atol)`: **{m3['gripper_exceed_counts']['gt_1e-4_atol']}**; `>5e-4`: {m3['gripper_exceed_counts']['gt_5e-4']}|",
            "",
            f"- 各检测器 `state_mismatch` 次数：`strict={m3['state_mismatch_by_detector']['strict']}`、"
            f"`stable={m3['state_mismatch_by_detector']['stable']}`、"
            f"`slow3={m3['state_mismatch_by_detector']['slow3']}`、"
            f"`C={m3['state_mismatch_by_detector']['C']}`",
            "",
            "## 4. `strict` / `stable` / `slow3` / `C` 离线影子触发对比",
            "",
            "|检测器|总查询|有触发场次|机会查询数|跨块 `c=1` 机会|`state_mismatch`|主要非机会原因|",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for d in SHADOW_DETECTORS:
        s = m4["by_detector"][d]
        top_reasons = ", ".join(
            f"{k}:{v}" for k, v in sorted(s["reasons"].items(), key=lambda kv: -kv[1]) if k != "opportunity"
        )[:90]
        lines.append(
            f"|`{d}`|{s['queries']}|{s['episodes_with_opportunity']}/{report['episodes_count']}|"
            f"{s['opportunity_queries']}|{s['cross_block_opportunities']}|{s['state_mismatches']}|{top_reasons or '—'}|"
        )
    lines.append("")
    for d, tr in m4["transitions_vs_strict"].items():
        lines.append(f"- `{d}` 相对 `strict` 逐查询转移：`{tr}`")

    sp = st_s["span_stats"]
    lines.extend(
        [
            "",
            "## 5. 交接跨度 `r - c`、`Late` 重合率与物理接触/释放对齐（以 `stable` 为准）",
            "",
            f"- `stable` 触发机会数：**{n_opp}**；跨度 `r - c`：Min/P50/P95/Max = "
            f"`{_fmt(sp['min'], 1)}` / `{_fmt(sp['p50'], 1)}` / `{_fmt(sp['p95'], 1)}` / `{_fmt(sp['max'], 1)}`"
            f"（`<=4`: {st_s['span_le_4']}，`<=6`: {st_s['span_le_6']}，`>=9`: {st_s['span_ge_9']}）",
            f"- `Late` 重合与倒挂：`Late == Early` = {st_s['late_eq_early']}（{_pct(st_s['late_eq_early'], n_opp)}），"
            f"`Late == Mid` = {st_s['late_eq_mid']}（{_pct(st_s['late_eq_mid'], n_opp)}），"
            f"`Late < Mid` = {st_s['late_lt_mid']}（{_pct(st_s['late_lt_mid'], n_opp)}），"
            f"三者全重合 = {st_s['all_three_eq']}（{_pct(st_s['all_three_eq'], n_opp)}）",
            f"- 预测 vs 物理接触：`global_c - right_bilateral_action` P50/Max = `{_fmt(m5['c_minus_right_bilateral']['p50'], 1)}` / `{_fmt(m5['c_minus_right_bilateral']['max'], 1)}`；"
            f"`global_r - left_release_action` P50/Max = `{_fmt(m5['r_minus_left_release']['p50'], 1)}` / `{_fmt(m5['r_minus_left_release']['max'], 1)}`",
            f"- 预测 vs 实际下发事件对：`global_c - realized_c` P50 = `{_fmt(m5['c_minus_realized_c']['p50'], 1)}`；"
            f"`global_r - realized_r` P50 = `{_fmt(m5['r_minus_realized_r']['p50'], 1)}`",
            f"- 影子截断步越界统计（`Early / Mid / Late`）：相对物理释放 `{m5['overrun_vs_phys_release']}`；相对实际释放 `{m5['overrun_vs_realized_r']}`",
        ]
    )
    return "\n".join(lines) + "\n"


def write_diagnostics(run_root, out_dir=None):
    out = Path(out_dir) if out_dir else Path(run_root)
    out.mkdir(parents=True, exist_ok=True)
    report = audit_l_stage(run_root)
    json_path = out / "l_stage_diagnostics.json"
    md_path = out / "l_stage_diagnostics.md"
    save(json_path, report)
    md_path.write_text(render_markdown(report))
    return report, json_path, md_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path, help="L-stage run root containing L/F15 or native/seed-*")
    parser.add_argument("--out", type=Path, help="Output directory (defaults to run_root)")
    args = parser.parse_args()
    report, json_path, md_path = write_diagnostics(args.run_root, args.out)
    print(f"episodes={report['episodes_count']} json={json_path} md={md_path}")


if __name__ == "__main__":
    main()

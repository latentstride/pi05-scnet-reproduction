"""Read the sealed 3dbc618 tables and score independent rc2 boundary slices."""

import argparse
import csv
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.transfer_events.common import checked, read, require, save
from scripts.compare_transfer_detectors import (
    DETECTORS,
    case,
    check_cases,
    counts,
    evaluate,
    experts,
    history,
    original,
    stress,
)

# Fingerprints of the 3dbc618 evidence. Never regenerate it on a missing file.
INPUTS = {
    "comparison.json": "612cb3bd23884f21f9b392e334aff5c56f65d8e39180e62d5aa25c25f58e5a66",
    "original.csv": "21f953ad2bd5226b5f023ddc88d96bced26ef4a138c8040911c125bf0bb76b43",
    "stress.csv": "46e853e27b4e0d62e765ebfade6300a4b36082f08ba8004949afce5b895fcf00",
    "check.csv": "2061063c9e23566401f409e3e20e13abfb6dd2d2289bf2af1e7d4c04fdb66892",
    "expert.csv": "3aeafd81bdf80cc744dafc513b06ad2cd8afa14658413127d38776e091affba1",
}
SEEDS = (6917, 7823, 8821, 9907)
OFFLINE = (*DETECTORS, "C")
POSITIONS = ("early", "mid", "late")
EARLY_KINDS = {"early", "small_early", "early_before", "early_at"}
NOISE_REASONS = {
    "early_release",
    "ambiguous_drift",
    "ambiguous_onset",
    "spike",
    "unconfirmed_rise",
    "release_reversed",
}
WINDOW_REASONS = {
    "close_outside_window",
    "release_outside_window",
    "no_release_in_window",
    "no_release",
}
RIGHT_REASONS = {
    "no_close",
    "right_chatter",
    "right_bounce",
    "right_reopened",
    "conflicting_events",
    "missing_history",
    "state_mismatch",
    "already_observed",
}


def baseline(folder, group):
    name = group + ".csv"
    summary = read(checked(folder / "comparison.json", INPUTS["comparison.json"]))
    with checked(folder / name, INPUTS[name]).open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["positive"] = row["positive"] == "True"
        for key in ("index", "scale", "c", "r", "predicted_c", "predicted_r", *POSITIONS):
            row[key] = int(row[key]) if row[key] else None
    require(counts(rows) == summary[group]["all"], "CSV vs JSON " + group)
    return rows


def fn_category(row):
    """Map an FN reason into noise / slow_release / window_limit / right_gripper."""
    reason = row["reason"]
    if reason == "weak_rise":
        if row["detector"] in ("slow3", "C") and row["r"] == 15:
            return "window_limit"
        return "slow_release"
    if reason in WINDOW_REASONS:
        return "window_limit"
    if reason in RIGHT_REASONS:
        return "right_gripper"
    if reason in NOISE_REASONS:
        return "noise"
    return "other:" + str(reason)


def boundaries():
    """Independent-seed breakdown curves (read-only; never used for threshold tuning)."""
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for _ in range(25):
            c = int(rng.integers(3, 9))
            r = int(rng.integers(c + 2, 13))
            x = case(c, r)
            x[:, 6] = np.minimum(1, x[:, 6] + 0.014)
            jitter = rng.uniform(-1, 1, 51)
            # 1. Right gripper near 0.05 threshold with increasing noise.
            for amplitude in (0, 200, 500, 1000):
                y = x.copy()
                y[:, 13] = np.clip(
                    np.where(np.arange(51) < c - 1, 0.0504, 0.0496) + amplitude * 1e-6 * jitter,
                    0,
                    1,
                )
                yield f"right_{amplitude}", 1, c, r, True, y, history(y)
            # 2. Time-correlated low-frequency drift: AR(1) and smooth random walk on both grippers.
            ar_innov = rng.uniform(-1, 1, (51, 2))
            ar = np.zeros((51, 2))
            ar[0] = ar_innov[0]
            for i in range(1, 51):
                ar[i] = 0.85 * ar[i - 1] + 0.15 * ar_innov[i]
            for amplitude in (200, 500, 1000):
                y = x.copy()
                y[:, [6, 13]] = np.clip(y[:, [6, 13]] + amplitude * 1e-6 * ar, 0, 1)
                yield f"ar1_{amplitude}", 1, c, r, True, y, history(y)
            rw_step = rng.uniform(-1, 1, (51, 2))
            rw = np.cumsum(rw_step, axis=0)
            rw = np.convolve(rw[:, 0], [0.25, 0.5, 0.25], mode="same")
            rw_r = np.convolve(np.cumsum(rw_step[:, 1]), [0.25, 0.5, 0.25], mode="same")
            rw2 = np.column_stack([rw, rw_r])
            rw2 -= rw2[0]
            for step_u in (50, 150, 300):
                y = x.copy()
                y[:, [6, 13]] = np.clip(y[:, [6, 13]] + step_u * 1e-6 * rw2, 0, 1)
                yield f"rw_{step_u}", 1, c, r, True, y, history(y)
            # 3. S-curve non-uniform slow release (clean and +/-0.0002 noisy).
            for duration in (8, 12, 16):
                y = x.copy()
                u = np.clip((np.arange(51) - r + 1) / duration, 0, 1)
                y[:, 6] = 0.014 + 0.9 * u**2 * (3 - 2 * u)
                for amplitude in (0, 200):
                    z = y.copy()
                    z[:, 6] = np.clip(z[:, 6] + amplitude * 1e-6 * jitter, 0, 1)
                    yield f"s{duration}_{amplitude}", duration, c, r, True, z, history(z)
            # 4. Independent hard negatives: mid-way pause, retract, and true early releases.
            for kind in ("pause", "retract", "early_before", "early_at"):
                y = x.copy()
                if kind in ("pause", "retract"):
                    y[r:, 6] = 0.014
                    y[r : r + 2, 6] += [0.018, 0.036]
                    if kind == "pause":
                        y[r + 2 :, 6] += 0.036
                    else:
                        y[r + 2, 6] += 0.018
                else:
                    onset = c - 1 if kind == "early_before" else c
                    y[onset:r, 6] += rng.uniform(0.001, 0.002)
                    y[:, 13] = np.where(np.arange(51) < c - 1, 0.0504, 0.0496)
                    y[:, 13] = np.clip(y[:, 13] + rng.uniform(-0.001, 0.001, 51), 0, 1)
                y[:, 6] = np.clip(y[:, 6] + 0.0002 * jitter, 0, 1)
                yield kind, 0, c, r, False, y, history(y)


def summarize_rows(rows, detectors=OFFLINE):
    by_det = defaultdict(list)
    for row in rows:
        by_det[row["detector"]].append(row)
    out = {}
    for det in detectors:
        rs = by_det.get(det, [])
        if not rs:
            continue
        pos = [x for x in rs if x["positive"]]
        neg = [x for x in rs if not x["positive"]]
        trig_pos = [x for x in pos if x["status"] in ("tp", "shift")]
        fps = [x for x in neg if x["status"] == "fp"]
        early_negs = [x for x in neg if x["kind"] in EARLY_KINDS]
        early_fps = [x for x in early_negs if x["status"] == "fp"]

        # Positive localization & safety
        c_err = sum(x["predicted_c"] != x["c"] for x in trig_pos)
        r_err = sum(x["predicted_r"] != x["r"] for x in trig_pos)
        r_late = sum(x["predicted_r"] > x["r"] for x in trig_pos)
        r_early = sum(x["predicted_r"] < x["r"] for x in trig_pos)
        pos_over_r = {p: sum(x[p] >= x["r"] for x in trig_pos) for p in POSITIONS}
        # Negative FP overrun vs nominal r and vs true early onset (c or c-1)
        fp_over_r = {p: sum(x[p] >= x["r"] for x in fps) for p in POSITIONS}
        early_fp_over_onset = {
            p: sum(
                x[p] >= (x["c"] - 1 if x["kind"] in ("early", "early_before") else x["c"])
                for x in early_fps
            )
            for p in POSITIONS
        }
        # Late vs Early / Mid overlap statistics on triggered positives
        late_stats = dict(
            triggered_positives=len(trig_pos),
            late_eq_early=sum(x["late"] == x["early"] for x in trig_pos),
            late_eq_mid=sum(x["late"] == x["mid"] for x in trig_pos),
            late_lt_mid=sum(x["late"] < x["mid"] for x in trig_pos),
            all_three_eq=sum(x["early"] == x["mid"] == x["late"] for x in trig_pos),
            short_d_le_4=sum(x["r"] - x["c"] <= 4 for x in trig_pos),
            short_d_le_6=sum(x["r"] - x["c"] <= 6 for x in trig_pos),
            short_d_le_8=sum(x["r"] - x["c"] <= 8 for x in trig_pos),
        )
        out[det] = dict(
            pos=len(pos),
            tp=sum(x["status"] == "tp" for x in pos),
            shift=sum(x["status"] == "shift" for x in pos),
            fn=sum(x["status"] == "fn" for x in pos),
            fn_by_category=dict(sorted(Counter(fn_category(x) for x in pos if x["status"] == "fn").items())),
            fn_by_reason=dict(sorted(Counter(x["reason"] for x in pos if x["status"] == "fn").items())),
            neg=len(neg),
            tn=sum(x["status"] == "tn" for x in neg),
            fp=len(fps),
            fp_by_kind=dict(sorted(Counter(x["kind"] for x in fps).items())),
            early_neg_total=len(early_negs),
            early_neg_fp=len(early_fps),
            c_err=c_err,
            r_err=r_err,
            r_early=r_early,
            r_late=r_late,
            pos_k_ge_r=pos_over_r,
            fp_k_ge_r=fp_over_r,
            early_fp_k_ge_onset=early_fp_over_onset,
            late_overlap=late_stats,
        )
    return out


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit(old_dir, out_dir, archive):
    out_dir.mkdir(parents=True, exist_ok=True)
    report = dict(
        baseline_inputs=INPUTS,
        independent_boundary_seeds=list(SEEDS),
        groups={},
        slices={},
    )
    # 1. Read-only audit of sealed 3dbc618 CSVs + Group C ablation on identical inputs.
    sealed_generators = [
        ("original", original()),
        ("stress", stress()),
        ("check", check_cases()),
        ("expert", experts(archive)),
    ]
    for group, gen in sealed_generators:
        rows = baseline(old_dir, group)
        c_rows = list(evaluate(gen, ("C",)))
        combined = rows + c_rows
        report["groups"][group] = summarize_rows(combined)
        if group == "original":
            # Verify clean 1x..3x regression subset (36 positives)
            clean123 = [x for x in combined if x["kind"] == "clean" and x["scale"] in (1, 2, 3) and x["positive"]]
            report["slices"]["original_clean_1to3x"] = summarize_rows(clean123)
        if group == "check":
            small_early = [x for x in combined if x["kind"] == "small_early"]
            report["slices"]["check_small_early_200"] = summarize_rows(small_early)
        if group == "expert":
            for kind in ("expert", "expert_noise", "expert_wide"):
                report["slices"][kind] = summarize_rows([x for x in combined if x["kind"] == kind])
        if group == "stress":
            for kind in ("bounded", "wide", "correlated"):
                report["slices"]["stress_" + kind] = summarize_rows(
                    [x for x in combined if x["kind"] == kind]
                )

    # 2. Independent-seed boundary breakdown suite.
    boundary_rows = list(evaluate(boundaries(), OFFLINE))
    write_rows(out_dir / "boundary.csv", boundary_rows)
    report["groups"]["boundaries"] = summarize_rows(boundary_rows)
    for kind in sorted({x["kind"] for x in boundary_rows}):
        report["slices"]["boundary_" + kind] = summarize_rows(
            [x for x in boundary_rows if x["kind"] == kind]
        )

    save(out_dir / "rc2_audit.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True, help="Directory containing 3dbc618 paired CSVs")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for rc2 audit")
    parser.add_argument("--archive", type=Path, default=os.getenv("ARCHIVE"))
    args = parser.parse_args()
    if not args.archive:
        parser.error("set ARCHIVE or --archive to read expert commands")
    report = audit(args.old, args.out, args.archive)
    for grp, stats in report["groups"].items():
        print(f"\n=== GROUP: {grp} ===")
        for det, s in stats.items():
            print(
                f"  {det:6s} | pos {s['tp']:4d}/{s['pos']:4d} (shift={s['shift']}, fn={s['fn']}) "
                f"| neg fp={s['fp']:3d}/{s['neg']:4d} (early_fp={s['early_neg_fp']}/{s['early_neg_total']}) "
                f"| c_err={s['c_err']} r_err={s['r_err']} pos_over={s['pos_k_ge_r']} "
                f"| fn_cat={s['fn_by_category']}"
            )


if __name__ == "__main__":
    main()

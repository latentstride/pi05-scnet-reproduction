"""Offline paired comparison. Inputs are expert commands and synthetic H50 blocks only."""

import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.transfer_events.common import DASH_HASH, checked, read, require, save
from experiments.transfer_events.observations import History
from experiments.transfer_events.policies import BENCHMARK_DETECTORS as DETECTORS
from experiments.transfer_events.policies import _detect, detect
from scripts.audit_transfer_events import reference

SEEDS = (107, 211, 307, 401, 503)


def case(c=6, r=12, rise=0.075377):
    x = np.zeros((51, 14))
    x[: c - 1, 13] = 1
    x[r:, 6] = np.minimum(np.arange(1, 52 - r) * rise, 1)
    return x


def original():
    """Reproduce the original seed-42 grid in the same RNG order."""
    rng = np.random.default_rng(42)
    for c in (3, 6, 9):
        for delay in (1, 3, 6, 9, 12):
            for slowdown in (1, 2, 3, 4):
                for kind in ("clean", "noise", "early", "bounce", "incomplete", "spike"):
                    r = c + delay
                    x = case(c, r, 0.075377 / slowdown)
                    x[: c - 1, 13] = np.linspace(1, 0.1, c - 1)
                    if kind == "noise":
                        x[:, 6] = np.clip(x[:, 6] + rng.uniform(-0.0002, 0.0002, 51), 0, 1)
                    elif kind == "early":
                        x[c - 1 :, 6] = 0.2
                    elif kind == "bounce":
                        x[c:, 13] = 1
                    elif kind == "incomplete":
                        x[c - 1 :, 13] = 0.06
                    elif kind == "spike":
                        x[r + 1 :, 6] = 0
                    expected = kind in ("clean", "noise") and r <= 15
                    yield kind, slowdown, c, r, expected, x, History()


def history(x, previous=None):
    if previous is None:
        previous = x[0].copy()
        previous[13] = 0.2
    return History((tuple(previous), tuple(x[0])), 1)


def stress():
    """New seeds, nonzero grip level and noise on both channels, shared across detectors."""
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for c in (1, 2, 5, 8, 11):
            for r in (c + 1, 14, 15, 16):
                for scale in (1, 2, 3, 4):
                    x = case(c, r, 0.075377 / scale)
                    x[:, 6] = np.minimum(1, x[:, 6] + 0.012)
                    x[c - 1 :, 13] = 0.01
                    for name, a in [("bounded", 0.0002), ("wide", 0.001), ("correlated", 0.0002)]:
                        y = x.copy()
                        jitter = rng.uniform(-a, a, (51, 2))
                        if name == "correlated":
                            for i in range(1, 51):
                                jitter[i] = 0.8 * jitter[i - 1] + 0.2 * jitter[i]
                        y[:, [6, 13]] = np.clip(y[:, [6, 13]] + jitter, 0, 1)
                        yield name, scale, c, r, r <= 15, y, history(y)
        # Each negative has a misleading rise or a right-close lookalike.
        for c in (3, 6, 9):
            for r in (c + 2, 12, 15):
                for name in (
                    "early",
                    "drift",
                    "spike",
                    "step",
                    "reopen",
                    "weak_then_real",
                    "chatter",
                    "reversal",
                ):
                    x = case(c, r)
                    x[:, 6] = np.minimum(1, x[:, 6] + 0.01)
                    if name == "early":
                        x[c - 1 : r, 6] = 0.02
                    if name == "drift":
                        x[:r, 6] += 0.00035 * np.arange(r)
                    if name == "spike":
                        x[r + 1 :, 6] = 0.01
                    if name == "step":
                        x[r:, 6] = 0.09
                    if name == "reopen":
                        x[r, 13] = 0.3
                    if name == "weak_then_real":
                        x[c + 1 : r, 6] = 0.013
                    if name == "chatter":
                        x[:, 13] = 0.0501
                        x[c - 1 :, 13] = 0.0499
                    if name == "reversal":
                        if r > 11:
                            continue
                        x[r:, 6] = 0.01
                        x[r : r + 3, 6] = [0.045, 0.08, 0.045]
                    x[:, 6] = np.clip(x[:, 6] + rng.uniform(-0.0002, 0.0002, 51), 0, 1)
                    yield name, 0, c, r, False, x, History()


CHECK_SEEDS = (1709, 2017, 3011, 4021)


def check_cases():
    """A second grid with randomized timings, profiles, backgrounds and new negatives."""
    for seed in CHECK_SEEDS:
        rng = np.random.default_rng(seed)
        for _ in range(50):
            c = int(rng.integers(1, 13))
            r = int(rng.integers(c + 1, 16))
            start = rng.uniform(0.005, 0.03)
            speed = rng.uniform(0.018, 0.085)
            x = case(c, r)
            x[:, 6] = start
            x[r:, 6] = np.minimum(1, start + np.cumsum(speed * rng.uniform(0.85, 1.15, 51 - r)))
            x[: c - 1, 13] = rng.uniform(0.1, 0.9)
            x[c - 1 :, 13] = rng.uniform(0.003, 0.035)
            for kind, a in [("random_bounded", 0.0002), ("random_wide", 0.001), ("random_clean", 0)]:
                y = x.copy()
                y[:, [6, 13]] = np.clip(y[:, [6, 13]] + rng.uniform(-a, a, (51, 2)), 0, 1)
                yield kind, 1, c, r, True, y, history(y)
            for kind in ("small_early", "plateau", "single_spike", "open_again", "no_release"):
                y = x.copy()
                if kind == "small_early":
                    y[c:r, 6] += rng.uniform(0.001, 0.002)
                if kind == "plateau":
                    y[r:, 6] = start + 0.08
                if kind == "single_spike":
                    y[r + 1 :, 6] = start
                if kind == "open_again":
                    y[r, 13] = 0.15
                if kind == "no_release":
                    y[:, 6] = start
                y[:, 6] = np.clip(y[:, 6] + rng.uniform(-0.0002, 0.0002, 51), 0, 1)
                yield kind, 0, c, r, False, y, history(y)


def experts(archive):
    path = archive / "02_百条轨迹与可视化/robotwin100_course/data/dashboard_data.json"
    items = read(checked(path, DASH_HASH))["trajectories"]
    require(len(items) == 100, "expert count")
    rng = np.random.default_rng(809)
    for t in items:
        q = np.asarray(t["state14"], float)
        _, C, U = reference(q)
        for name, a in [("expert", 0), ("expert_noise", 0.0002), ("expert_wide", 0.001)]:
            z = q.copy()
            if a:
                z[:, [6, 13]] = np.clip(z[:, [6, 13]] + rng.uniform(-a, a, (len(z), 2)), 0, 1)
            for offset in range(15):
                base = (C - 1 + offset) // 15 * 15 - offset
                x = z[base : base + 51]
                require(base >= 1 and len(x) == 51, "expert H50 range")
                yield name, 1, C - base, U - base, U <= base + 15, x, history(x, z[base - 1])


def evaluate(cases, detectors=DETECTORS):
    """TP requires the exact clean reference pair. Count wrong timing separately."""
    for idx, (kind, scale, c, r, positive, x, h) in enumerate(cases):
        for detector in detectors:
            if detector == "C":
                reason, events, info = _detect(x[0], x[1:], h, 15, band=0.0, third=True)
            else:
                reason, events, info = detect(x[0], x[1:], h, 15, detector)
            predicted = reason == "opportunity"
            match = events == dict(c=c, r=r)
            if positive:
                status = ("tp" if match else "shift") if predicted else "fn"
            else:
                status = "fp" if predicted else "tn"
            yield dict(
                index=idx,
                kind=kind,
                scale=scale,
                detector=detector,
                c=c,
                r=r,
                positive=positive,
                status=status,
                reason="event" if predicted else reason,
                predicted_c=events.get("c"),
                predicted_r=events.get("r"),
                early=info["positions"].get("Early"),
                mid=info["positions"].get("Mid"),
                late=info["positions"].get("Late"),
            )


def counts(records):
    by_detector = {d: Counter() for d in DETECTORS}
    for record in records:
        by_detector[record["detector"]][record["status"]] += 1
    return by_detector


def compare(out, archive):
    out.mkdir(parents=True, exist_ok=False)
    result = {
        "numpy": np.__version__,
        "stress_seeds": SEEDS,
        "check_seeds": CHECK_SEEDS,
        "original_seed": 42,
        "expert_seed": 809,
        "dashboard_sha256": DASH_HASH,
    }
    for group, cases in [
        ("original", original()),
        ("stress", stress()),
        ("check", check_cases()),
        ("expert", experts(archive)),
    ]:
        records = list(evaluate(cases))
        with (out / (group + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        detail = {"all": counts(records)}
        for field in ("kind", "scale"):
            for key in sorted({v[field] for v in records}):
                detail[str(key)] = counts(v for v in records if v[field] == key)
        # Same input, paired before/after counts, independently for both classes.
        baseline = {v["index"]: v["status"] for v in records if v["detector"] == "strict"}
        transitions = {
            d: Counter(baseline[v["index"]] + "->" + v["status"] for v in records if v["detector"] == d)
            for d in DETECTORS[1:]
        }
        result[group] = dict(detail, transitions=transitions)
        for key, stats in detail.items():
            print(group, key, "  ".join(f"{d}: {dict(c)}" for d, c in stats.items()))
    save(out / "comparison.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=os.getenv("ARCHIVE"))
    args = parser.parse_args()
    if not args.archive:
        parser.error("set ARCHIVE or --archive to read expert commands")
    compare(args.out, args.archive)

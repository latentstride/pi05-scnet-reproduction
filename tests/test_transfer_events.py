import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.transfer_events.common import TIMINGS
from experiments.transfer_events.observations import (
    History,
    Observation,
    commit_execution,
)
from experiments.transfer_events.policies import ARMS, Config, select_prefix
from experiments.transfer_events.replay_prefix import replay
from experiments.transfer_events.run_episode import virtual_episode


def case(c=6, r=12, rise=0.075377):
    x = np.zeros((51, 14))
    x[: c - 1, 13] = 1
    x[r:, 6] = np.minimum(np.arange(1, 52 - r) * rise, 1)
    return x


def choose(x, method="Early", h=History(), n=600):
    return select_prefix(x[0], x[1:], h, n, Config(method))


class TestPolicy(unittest.TestCase):
    def test_timing(self):
        for r, expected in [(12, [6, 9, 8]), (15, [6, 10, 11]), (16, [15] * 3), (7, [6] * 3)]:
            self.assertEqual([choose(case(r=r), m).k for m in TIMINGS], expected)
        x = case(r=15)
        x[16, 6] = x[15, 6]
        self.assertEqual(choose(x).reason, "spike")

    def test_cross(self):
        x = case(1, 9)
        prev = x[0].copy()
        prev[13] = 0.4
        h = commit_execution(History(), x[:1], Observation(tuple(prev), 1, False, False), 1)
        self.assertEqual(choose(x, h=h).k, 1)
        self.assertEqual(choose(x).reason, "missing_history")
        self.assertEqual(choose(x, h=History((x[0], x[0]))).reason, "already_observed")
        x[0, 2] = 1
        self.assertEqual(choose(x, h=h).reason, "state_mismatch")

    def test_rejections(self):
        for i, col, v, reason in [
            (4, 6, 0.1, "early_release"),
            (8, 13, 0.5, "right_reopened"),
            (8, 6, 0.001, "spike"),
            (13, 6, 0.08, "event"),
            (14, 6, 0, "conflicting_events"),
        ]:
            x = case()
            x[i, col] = v
            self.assertEqual(choose(x).reason, reason)
        x = case()
        x[8:10, 6] = [0.001, 0.002]
        self.assertEqual(choose(x).reason, "weak_rise")
        self.assertEqual(choose(case(), h=History(used=True)).reason, "used")

    def test_budget(self):
        x = case()
        self.assertEqual(choose(x, n=3).k, 3)
        for n in (0, 2, 6, 7, 15, 600):
            rows, logs, stop = virtual_episode(
                x[0], lambda *_: x[1:], Config("Early"), success_after=n or None, budget=600 if n else 0
            )
            self.assertEqual(len(rows), n)
            self.assertEqual(sum(a["trigger_used"] for a in logs), int(n > 6))
            if n:
                self.assertEqual(stop, "official_success")
        h = commit_execution(History(), x[1:3], Observation(tuple(x[0]), 6, True, True), 2)
        np.testing.assert_array_equal(h.tail, x[1:3])
        self.assertFalse(h.used)

    def test_illegal(self):
        x = case()
        for v in [np.nan, np.inf, -0.1, 1.01]:
            x[-1, 13] = v
            with self.assertRaises(ValueError):
                choose(x)
        with self.assertRaises(ValueError):
            choose(x[:, :13])
        with self.assertRaises(ValueError):
            choose(case(), n=0)
        with self.assertRaises(TypeError):
            select_prefix(x[0], x[1:], History(), 3, Config(), seed=3)

    def test_fixed_differential(self):
        for k in [8, 15]:
            for end in [2, 288, 600]:
                rng = np.random.default_rng(42)
                blocks = rng.random((75, 50, 14))
                calls = []

                def query(i, s):
                    calls.append((i, s))
                    return blocks[i]

                for _ in range(2):
                    calls.clear()
                    rows, log, stop = virtual_episode(
                        np.zeros(14), query, Config(f"F{k}"), success_after=end if end < 600 else None
                    )
                    # Independent transcription of original loop with action-count termination.
                    expected = []
                    for q, b in enumerate(blocks):
                        self.assertEqual(calls[q][0], q)
                        np.testing.assert_array_equal(
                            calls[q][1], expected[-1] if expected else np.zeros(14)
                        )
                        for row in b[:k]:
                            if len(expected) >= end:
                                break
                            expected.append(row.copy())
                        if len(expected) == end:
                            break
                    np.testing.assert_array_equal(expected, rows)
                    self.assertEqual(len(log), q + 1)
                    self.assertEqual(stop, "official_success" if end < 600 else "native_step_limit")

    def test_non_event(self):
        x = case()
        for slot, n in [(None, 40), ((1, 4), 41)]:
            rows, log, _ = virtual_episode(x[0], lambda *_: x[1:], Config("M", slot))
            self.assertEqual((len(rows), len(log)), (600, n))
        x[:] = 0
        for m in (*TIMINGS, "F15", "F8"):
            self.assertEqual(choose(x, m).k, 8 if m == "F8" else 15)

    def test_pace(self):
        x = case()

        def f(n):
            return select_prefix(x[0], x[1:], History(), n, Config("PACE15", threshold=0.01)).k

        with patch.dict("sys.modules", {"pace.core": None}):
            with self.assertRaisesRegex(RuntimeError, "PACE15"):
                f(20)
        try:
            from pace import core
        except ImportError:
            self.skipTest("optional pinned pace/src and scipy")
        self.assertEqual(f(20), 15)
        with patch.object(core, "select_horizon", return_value=12) as mock:
            self.assertEqual(f(3), 3)
            mock.assert_called_once()
            self.assertEqual(mock.call_args.kwargs, dict(arms=ARMS, max_horizon=15))
            self.assertEqual(mock.call_args.args[0].shape, (50, 14))

    @unittest.skipUnless(os.getenv("ARCHIVE"), "local expert fixture")
    def test_expert(self):
        data = (
            Path(os.environ["ARCHIVE"])
            / "02_百条轨迹与可视化/robotwin100_course/data/dashboard_data.json"
        )
        if not data.is_file():
            self.skipTest("no dashboard")
        t = next(
            t
            for t in json.loads(data.read_text())["trajectories"]
            if t["episode"] == 0 and t["robot"] == "aloha-agilex"
        )
        x = np.array(t["state14"][180:231])
        self.assertEqual([choose(x, m).k for m in TIMINGS], [6, 10, 11])

    def test_replay(self):
        x = case()
        calls = []

        class Sink:
            def __init__(self):
                self.tick = 0

            def step(self, row):
                self.tick += 1
                self.state = row

            def snapshot(self):
                return self.state, {"head": np.array([2])}, dict(tick=self.tick)

        def query(q, s, images):
            calls.append((q, tuple(s), int(images["head"][0])))
            return x[1:]

        results = replay(
            x[1:7], x[1:], 6, {"head": np.array([1])}, 8, Sink, query, lambda *_: np.zeros((50, 14))
        )
        a, b, c, d = results.values()
        for field in ("prefix_digest", "tail_digest", "end_state", "next_index", "rows"):
            self.assertEqual(a[field], c[field])
        self.assertIsNone(a["output_digest"])
        self.assertIsNotNone(c["output_digest"])
        self.assertEqual(b["noise_spec"], d["noise_spec"])
        self.assertEqual(calls[0][:2], calls[1][:2])
        self.assertNotEqual(calls[0][-1], calls[1][-1])
        self.assertEqual([r["next_index"] for r in results.values()], [8, 9, 8, 9])

    def test_synthetic_sweep(self):
        rng = np.random.default_rng(42)
        errors = []
        minimum = {}
        counts = [0, 0]
        for c in (3, 6, 9):
            for delay in (1, 3, 6, 9, 12):
                for slowdown in (1, 2, 3, 4):
                    for kind in ("clean", "noise", "early", "bounce", "incomplete", "spike"):
                        r = c + delay
                        x = case(c, r, 0.075377 / slowdown)
                        x[: c - 1, 13] = np.linspace(1, 0.1, c - 1)
                        if kind == "noise":
                            x[:, 6] = np.clip(x[:, 6] + rng.uniform(-0.0002, 0.0002, 51), 0, 1)
                        if kind == "early":
                            x[c - 1 :, 6] = 0.2
                        if kind == "bounce":
                            x[c, 13] = 1
                            x[c + 1 :, 13] = 1
                        if kind == "incomplete":
                            x[c - 1 :, 13] = 0.06
                        if kind == "spike":
                            x[r + 1 :, 6] = 0
                        expected = kind in ("clean", "noise") and r <= 15
                        counts[int(expected)] += 1
                        d = choose(x)
                        if d.reason == "event":
                            self.assertTrue(c <= d.k < d.predicted_events["r"] <= 15)
                        if expected != (d.reason == "event"):
                            errors.append((c, r, slowdown, kind, d.reason, expected))
                            minimum.setdefault(
                                (kind, slowdown), [c, r, d.reason, x[: r + 2, 6].tolist()]
                            )
        print(
            "synthetic n_neg/n_pos",
            counts,
            "FP",
            sum(not x[-1] for x in errors),
            "FN",
            sum(x[-1] for x in errors),
            "first",
            errors[:2],
        )
        from collections import Counter

        print("miss counts", Counter((e[3], e[2]) for e in errors), "minimal examples", minimum)
        self.assertFalse(any(not x[-1] for x in errors))
        self.assertFalse(any(x[2] <= 3 and x[3] == "clean" for x in errors))

    def test_realized_pairs(self):
        from experiments.transfer_events.summarize_pairs import realized

        self.assertTrue(realized(case(), [0, 6])["pairs"][0]["observed"])
        self.assertFalse(realized(case(), [0, 12])["pairs"][0]["observed"])
        self.assertEqual(realized(case()[:12], [0])["problems"], ["no_release"])

    def test_right_close_ramps_and_truth_isolation(self):
        for duration in (1, 2, 4, 8):
            x = case(c=duration + 2, r=duration + 5)
            x[: duration + 1, 13] = np.linspace(1, 0.1, duration + 1)
            decisions = []
            for truth in (False, True):
                observation = {"state": x[0], "contact": truth, "success": truth}
                decisions.append(
                    select_prefix(observation["state"], x[1:], History(), 600, Config("Early"))
                )
            self.assertEqual(decisions[0], decisions[1])
            self.assertEqual(decisions[0].k, duration + 2)
        with self.assertRaises(ValueError):
            Config("RUA")

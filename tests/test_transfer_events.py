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
from experiments.transfer_events.policies import (
    ARM_INDICES,
    ARMS,
    DEFAULT_DETECTOR,
    GRIPPER_INDICES,
    Config,
    select_prefix,
)
from experiments.transfer_events.replay_prefix import replay
from experiments.transfer_events.run_episode import parse_cli, virtual_episode
from scripts.compare_transfer_detectors import case, counts, evaluate, original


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
        data = list(evaluate(original()))
        summary = counts(data)
        self.assertEqual(summary["strict"], dict(tp=41, fn=55, tn=264))
        self.assertEqual(summary["stable"], dict(tp=71, fn=25, tn=264))
        self.assertEqual(summary["slow3"], dict(tp=90, fn=6, tn=264))
        self.assertEqual(summary["wide"], dict(tp=71, fn=25, tn=264))
        self.assertTrue(
            all(
                d["r"] == 15 and d["scale"] == 4
                for d in data
                if d["detector"] == "slow3" and d["status"] == "fn"
            )
        )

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

    def test_first_significant_rise(self):
        x = case(r=15)
        x[:15, 6] = 0.012 + np.resize([-0.0002, 0.0002], 15)
        original_input = x.copy()
        for name, k in zip(TIMINGS, [6, 10, 11]):
            d = choose(x, name)
            self.assertEqual((d.reason, d.k, d.predicted_events), ("event", k, dict(c=6, r=15)))
            shadow = choose(x, "F15")
            self.assertEqual(shadow.k, 15)
            self.assertEqual(shadow.diagnostics["positions"][name], k)
        np.testing.assert_array_equal(x, original_input)
        self.assertEqual(
            select_prefix(x[0], x[1:], History(), 600, Config("Early", detector="strict")).reason,
            "early_release",
        )
        # Do not relabel a failed onset as the next large command.
        x[8, 6] = 0.014
        self.assertEqual(choose(x).reason, "spike")
        x = case()
        x[7:12, 6] = np.arange(1, 6) * 0.00025
        self.assertEqual(choose(x).reason, "ambiguous_drift")
        x = case()
        x[11, 6] = 0.003
        self.assertEqual(choose(x).reason, "ambiguous_onset")

    def test_small_motion_and_reversal(self):
        x = case()
        x[:5, 13] = 0.0501
        x[5:, 13] = 0.0499
        self.assertEqual(choose(x).reason, "right_chatter")
        x = case(1, 7)
        prev = x[0].copy()
        prev[13] = 0.0501
        x[:2, 13] = 0.0499
        h = History((tuple(prev), tuple(x[0])), 1)
        self.assertEqual(choose(x, h=h).reason, "right_chatter")
        x = case()
        x[12:16, 6] = [0.035, 0.07, 0.035, 0.0]
        self.assertEqual(choose(x).reason, "release_reversed")
        x = case(r=15)
        x[16, 6] = x[15, 6] + 0.0003
        self.assertEqual(choose(x).reason, "unconfirmed_rise")

    def test_slow_confirmation_keeps_onset_and_budget(self):
        def slow(x, remaining=600):
            return select_prefix(x[0], x[1:], History(), remaining, Config("Late", detector="slow3"))

        x = case(r=14, rise=0.0188)
        self.assertEqual(choose(x).reason, "weak_rise")
        self.assertEqual(slow(x).predicted_events, dict(c=6, r=14))
        self.assertEqual(slow(x).k, 10)
        self.assertEqual(slow(x).diagnostics["confirmation_rows"], 3)
        self.assertEqual(slow(x, 14).k, 14)
        x[16, 13] = 0.1
        self.assertEqual(slow(x).reason, "right_reopened")
        x = case(r=15, rise=0.0188)
        self.assertEqual(slow(x).k, 15)
        x[17:, 6] = 1
        self.assertEqual(slow(x).k, 15)
        x = case(r=10, rise=0.0188)
        x[12, 6] = x[11, 6]
        self.assertEqual(slow(x).reason, "weak_rise")

    def test_stress_and_randomized_profiles(self):
        from scripts.compare_transfer_detectors import check_cases, stress

        for sweep, positives, negatives in [(stress, 900, 630), (check_cases, 600, 1000)]:
            records = list(evaluate(sweep()))
            summary = counts(records)
            for detector in ("strict", "stable", "slow3", "wide"):
                row = summary[detector]
                self.assertEqual(row["tp"] + row["fn"] + row["shift"], positives)
                self.assertEqual(row["tn"] + row["fp"], negatives)
            for detector in ("stable", "slow3"):
                self.assertEqual(summary[detector]["tn"], negatives)
                self.assertEqual(summary[detector]["shift"], 0)
                self.assertGreater(summary[detector]["tp"], summary["strict"]["tp"])
            self.assertGreater(summary["slow3"]["tp"], summary["stable"]["tp"])
            self.assertGreater(summary["wide"]["fp"], 0)

    def test_cross_block_state_tolerance(self):
        base = case(1, 9)
        base[:, 6] = np.minimum(1, base[:, 6] + 0.01)
        base[:, 13] = 0.01
        prev = base[0].copy()
        prev[13] = 0.4
        h = commit_execution(History(), base[:1], Observation(tuple(prev), 1, False, False), 1)
        self.assertEqual(h.query_index, 1)

        # 1e-5 drift across all 14 dims: non-strict passes, strict stays exact.
        x_1e5 = base.copy()
        x_1e5[0] += 1e-5
        for detector in ("stable", "slow3"):
            d = select_prefix(x_1e5[0], x_1e5[1:], h, 600, Config("Early", detector=detector))
            self.assertEqual(d.reason, "event")
            self.assertEqual(d.k, 1)
            self.assertEqual(d.predicted_events, dict(c=1, r=9))
            self.assertTrue(d.diagnostics["cross_block"])
        self.assertEqual(
            select_prefix(x_1e5[0], x_1e5[1:], h, 600, Config("Early", detector="strict")).reason,
            "state_mismatch",
        )

        # 1e-3 arm-only TOPP residual: non-strict passes, strict rejects.
        x_arm_1e3 = base.copy()
        x_arm_1e3[0, list(ARM_INDICES)] += 1e-3
        for detector in ("stable", "slow3"):
            d = select_prefix(x_arm_1e3[0], x_arm_1e3[1:], h, 600, Config("Early", detector=detector))
            self.assertEqual((d.reason, d.k), ("event", 1))
        self.assertEqual(
            select_prefix(x_arm_1e3[0], x_arm_1e3[1:], h, 600, Config("Early", detector="strict")).reason,
            "state_mismatch",
        )

        # 1e-2 arm drift and large arm jump: all detectors reject.
        for delta in (1e-2, 0.1, 1.0):
            x_bad = base.copy()
            x_bad[0, 2] += delta
            for detector in ("strict", "stable", "slow3"):
                d = select_prefix(x_bad[0], x_bad[1:], h, 600, Config("Early", detector=detector))
                self.assertEqual((d.reason, d.k), ("state_mismatch", 15))

        # Gripper mismatch on col 6 or col 13: all detectors reject.
        for col in GRIPPER_INDICES:
            for delta in (5e-4, 1e-3, 1e-2, 0.03):
                x_grip = base.copy()
                x_grip[0, col] += delta
                for detector in ("strict", "stable", "slow3"):
                    d = select_prefix(x_grip[0], x_grip[1:], h, 600, Config("Early", detector=detector))
                    self.assertEqual((d.reason, d.k), ("state_mismatch", 15))

    def test_detector_defaults_and_cli_blocking(self):
        self.assertEqual(DEFAULT_DETECTOR, "stable")
        self.assertEqual(Config().detector, "stable")
        with self.assertRaises(ValueError):
            Config("Early", detector="wide")
        with self.assertRaises(ValueError):
            Config("Early", detector="unknown")
        cfg, rest = parse_cli(["--method", "Early", "extra"])
        self.assertEqual((cfg.method, cfg.detector, rest), ("Early", "stable", ["extra"]))
        for det in ("strict", "stable", "slow3"):
            cfg, _ = parse_cli(["--method", "Mid", "--detector", det])
            self.assertEqual(cfg.detector, det)
        with self.assertRaises(SystemExit):
            parse_cli(["--method", "Early", "--detector", "wide"])

    def test_expert_noise_all_offsets(self):
        from scripts.compare_transfer_detectors import experts

        if not os.environ.get("ARCHIVE"):
            self.skipTest("needs local dashboard")
        archive = Path(os.environ["ARCHIVE"])
        if not (archive / "02_百条轨迹与可视化/robotwin100_course/data/dashboard_data.json").exists():
            self.skipTest("no dashboard")
        records = list(evaluate(experts(archive)))
        for kind in ("expert", "expert_noise"):
            by_detector = counts(d for d in records if d["kind"] == kind)
            for detector in ("stable", "slow3"):
                self.assertEqual(by_detector[detector], dict(tp=600, tn=900))

import ast
import json
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from experiments.transfer_events.common import (
    FINAL,
    H_HASH,
    ROOT,
    digest,
    protocol_detector,
    read,
    save,
    sha,
)
from experiments.transfer_events.pilot import (
    L_SEEDS,
    Pilot,
    guard,
    package,
    pilot_detector,
    resolve_session_config,
    resume,
    stop,
    verify_probe,
    wait_ready,
)
from experiments.transfer_events.plan import SEEDS, build, freeze_inputs, schedule, verify_plan
from experiments.transfer_events.policies import ARM_INDICES, Config
from experiments.transfer_events.run_episode import Controller
from scripts.compare_transfer_detectors import case
from experiments.transfer_events.summarize_pairs import (
    CAMERAS,
    paired,
    summarize,
    validate,
)


def model():
    return dict(
        weights="EMA",
        format="safetensors",
        ema_decay=0.99,
        denoise_steps=10,
        norm_stats=read(FINAL / "norm_stats.json"),
    )


def fixture(root, plan, job, attempt=1):
    method, seed = job["method"], job["seed"]
    folder = root / method / f"{seed}-{attempt}"
    out = folder / "native" / f"seed-{seed}"
    pred = out / "predictions"
    pred.mkdir(parents=True)
    (folder / "service").mkdir()
    save(
        folder / "config.json",
        dict(
            method=method,
            seed=seed,
            attempt=attempt,
            config_sha256=plan["config_sha256"],
            protocol=plan["protocol"],
            git_sha="a" * 40,
            environment_sha256="b" * 64,
            patch_sha256="c" * 64,
        ),
    )
    save(
        folder / "runtime.json",
        dict(
            exit_code=0,
            wall_seconds=1,
            git_sha="a" * 40,
            environment_sha256="b" * 64,
            patch_sha256="c" * 64,
        ),
    )
    save(folder / "service/model.json", model())
    save(out / "model.json", model())
    (out / "head.mp4").write_bytes(b"0000ftyp_fixture")
    reference = read(FINAL / "native-setup-seed0.json")
    save(
        out / "setup.json",
        dict(
            source_sha256=reference["source_sha256"],
            native_step_limit=600,
            dt=0.004,
            initial_block_pose=[0] * 7,
            initial_target_pose=[1] * 7,
            initial_qpos=[[0] * 7] * 2,
            initial_drive=[0] * 14,
            settings=dict(
                camera=reference["settings"]["camera"],
                domain_randomization=reference["settings"]["domain_randomization"],
                task_name="handover_block",
                task_config="demo_clean",
                embodiment=["ARX-X5"] * 2,
                embodiment_dis=0.6,
            ),
        ),
    )
    x = np.zeros((50, 14))
    path = pred / "query-000.npz"
    img = np.zeros((240, 320, 3), np.uint8)
    img[1] = 1
    np.savez_compressed(path, state=x[0], actions=x, **{k: img + i for i, k in enumerate(CAMERAS)})
    agent = Controller(Config(method, job["schedule"], job["threshold"]))
    d = agent.commit(x[0], x[:2], agent.choose(x[0], x, 600), True)
    d.update(action_start=0, inference_ms=1, prediction_sha256=sha(path))
    (out / "decisions.jsonl").write_text(json.dumps(d) + "\n")
    frames = [
        dict(
            tick=i,
            action_index=i - 1 if i else None,
            query_index=0 if i else None,
            native_success=i == 2,
            bilateral=[False, False],
            contacts=[],
            support_contact=True,
            lift_mm=0,
            drive=x[0].tolist(),
            box_functional_point=[0] * 3,
            target_functional_point=[0] * 3,
        )
        for i in range(3)
    ]
    (out / "physics.jsonl").write_text("".join(json.dumps(f) + "\n" for f in frames))
    common = dict(
        status="finished",
        seed=seed,
        actions=2,
        queries=1,
        grasped=False,
        transferred_to_right=False,
        stop_reason="official_success",
    )
    save(
        out / "complete.json",
        dict(**common, method=method, native_success=True, native_eval_success=True, physics_ticks=2),
    )
    save(folder / "native-summary.json", [dict(**common, model="native", official_check_success=True)])
    return folder, out


class Receipts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = build("D1")
        self.job = self.plan["runs"][0]
        self.folder, self.out = fixture(self.root, self.plan, self.job)

    def test_native_compatible(self):
        subprocess.run(
            [
                __import__("sys").executable,
                "-B",
                ROOT / "experiments/final_clean150_ema/summarize_native.py",
                self.folder,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        self.assertTrue(validate(self.folder, self.plan, self.job)["success"])

    def test_corruption(self):
        for path, key, value in [
            (self.out / "complete.json", "seed", -1),
            (self.out / "complete.json", "method", "F8"),
            (self.out / "complete.json", "stop_reason", "native_step_limit"),
            (self.out / "complete.json", "native_eval_success", False),
            (self.out / "complete.json", "native_success", False),
            (self.out / "complete.json", "native_success", 1),
            (self.out / "complete.json", "status", "error"),
            (self.out / "complete.json", "actions", 601),
            (self.out / "model.json", "weights", "online"),
            (self.folder / "config.json", "config_sha256", "0" * 64),
            (self.folder / "runtime.json", "exit_code", 1),
        ]:
            with self.subTest(key=key):
                old = read(path)
                save(path, {**old, key: value})
                with self.assertRaises(ValueError):
                    validate(self.folder, self.plan, self.job)
                save(path, old)
        for f in ["physics.jsonl", "decisions.jsonl", "head.mp4"]:
            p = self.out / f
            old = p.read_bytes()
            p.write_bytes(b"")
            with self.assertRaises(ValueError):
                validate(self.folder, self.plan, self.job)
            p.write_bytes(old)

    def test_retry(self):
        retry, _ = fixture(self.root, self.plan, self.job, 2)
        report = summarize(self.plan, [retry, self.folder])
        self.assertEqual(len(report["issues"]), 1)
        self.assertEqual(report["valid"], 1)
        self.assertNotIn("pairs", report)
        with self.assertRaises(RuntimeError):
            summarize(self.plan, [retry, retry])
        (self.out / "complete.json").unlink()
        report = summarize(self.plan, [retry, self.folder])
        self.assertEqual(report["valid"], 1)
        self.assertEqual(len(report["missing"]), 49)

    def test_pair_integrity(self):
        other, out = fixture(self.root, self.plan, self.plan["runs"][1])
        for path, key, v in [
            (out / "setup.json", "initial_target_pose", [2] * 7),
            (other / "config.json", "git_sha", "e" * 40),
        ]:
            old = read(path)
            save(path, {**old, key: v})
            if key == "git_sha":
                rt = other / "runtime.json"
                save(rt, {**read(rt), key: v})
            with self.assertRaises(ValueError):
                summarize(self.plan, [self.folder, other])
            save(path, old)

    def test_table(self):
        b = {s: dict(success=s < 60 or 72 <= s < 80) for s in range(100)}
        c = {s: dict(success=s < 72) for s in range(100)}
        t = paired(b, c)
        self.assertEqual(
            [t[k] for k in ("a", "b", "c", "d", "baseline", "candidate", "delta_pp")],
            [60, 12, 8, 20, 0.68, 0.72, 4],
        )
        self.assertAlmostEqual(t["mcnemar_exact"], 0.5034446716308594)
        self.assertEqual(paired(b, b)["mcnemar_exact"], 1)
        self.assertEqual(t, paired(b, c))
        print("synthetic table", t)

    def test_plans(self):
        self.assertEqual([len(build(s)["runs"]) for s in ("L", "D1")], [10, 50])
        draws = [None, [2, 4]] * 5
        self.assertIn(None, schedule(draws))
        for split, n in [("D2", 80), ("H", 200)]:
            with self.assertRaises(ValueError):
                build(split)
            freeze = dict(
                candidate="Mid",
                split=split,
                frozen=True,
                git_sha="f" * 40,
                patch_sha256="c" * 64,
                environment_sha256="b" * 64,
                analysis_sha256="d" * 64,
                policy_sha256="e" * 64,
                seed_list_sha256=digest(SEEDS[split]),
                holdout_sha256=H_HASH,
                schedule=schedule(draws),
                d1_interventions=draws,
                pace_threshold=0.01,
                calibration_sha256="f" * 64,
            )
            from experiments.transfer_events.plan import freeze_inputs

            freeze.update(freeze_inputs(split))
            with self.assertRaises(ValueError):
                build(split, dict(freeze, analysis_sha256="0" * 64))
            with self.assertRaisesRegex(ValueError, "detector"):
                build(split, freeze, detector="slow3")
            p = build(split, freeze)
            verify_plan(p)
            self.assertEqual(len(p["runs"]), n)
            if split == "H":
                self.assertEqual([j["method"] for j in p["runs"][:4]], ["F15", "Mid", "Mid", "F15"])
            p["runs"].pop()
            with self.assertRaises(ValueError):
                verify_plan(p)

    def test_notebook_static_only(self):
        nb = read(ROOT / "notebooks/arx_g4.ipynb")
        self.assertEqual(len(nb["cells"]), 8)
        for i, cell in enumerate(nb["cells"]):
            if not i:
                self.assertEqual(cell["cell_type"], "markdown")
                continue
            self.assertIsNone(cell["execution_count"])
            self.assertEqual(cell["outputs"], [])
            code = "".join(cell["source"])
            tree = ast.parse(code)
            if i == 1:
                values = {
                    n.targets[0].id: ast.literal_eval(n.value)
                    for n in tree.body
                    if isinstance(n, ast.Assign)
                }
                self.assertEqual(
                    values,
                    dict(
                        enabled=False,
                        stage="NONE",
                        seeds=[],
                        max_cu=0,
                        max_minutes=0,
                        max_runs=0,
                        renderer_verified=False,
                    ),
                )
            if 2 <= i <= 6:
                self.assertIn("step(", code)
            self.assertNotRegex(
                code,
                r"hf_[A-Za-z0-9]{12}|https?://|drive.mount|google.colab|pip install|/Users/|connect\(",
            )

    def test_guard(self):
        cfg = read(ROOT / "experiments/transfer_events/configs/pilot.example.json")
        with self.assertRaises(ValueError):
            guard(cfg)
        cfg.update(
            enabled=True,
            stage="PILOT",
            seeds=[0],
            max_runs=1,
            max_minutes=10,
            max_cu=1,
            cu_rate=12,
            reserve_s=1,
            episode_s=2,
            disk_gib=1,
            allocation_start=time.time(),
            operator="test",
            image="fixture",
            git_sha="f" * 40,
            patch_sha256="f" * 64,
            sources=["fixture"],
            dedicated=True,
            run_id="test",
            store=str(self.root),
        )
        self.assertAlmostEqual(guard(cfg), 300, delta=1)
        for k, v in [
            ("seeds", [5]),
            ("seeds", [2026122200]),
            ("stage", "H"),
            ("cu_rate", 0),
            ("max_cu", float("nan")),
            ("max_runs", 3),
        ]:
            with self.assertRaises(ValueError):
                guard({**cfg, k: v})

    def test_timeout(self):
        process = Mock()
        process.poll.return_value = None
        with self.assertRaises(TimeoutError):
            wait_ready(process, self.root, 0, Mock())
        process.wait.side_effect = [subprocess.TimeoutExpired("fake", 1), 0]
        stop(process)
        process.kill.assert_called_once()

    def test_resume(self):
        dest = self.root / "private"
        dest.mkdir()
        (dest / "run-01").mkdir()
        package(self.folder, dest, "run-02", False)
        self.assertIsNone(resume(dest, "run"))
        folder, _ = fixture(self.root, self.plan, self.job, 3)
        package(folder, dest, "run-03", True, {"success": False})
        self.assertFalse(resume(dest, "run")["record"]["success"])
        self.assertIsNone(resume(dest, "changed"))
        (dest / "run-03/result.tar.gz").write_bytes(b"bad")
        with self.assertRaises(ValueError):
            resume(dest, "run")

    def test_full_development_batch(self):
        roots = [self.folder] + [fixture(self.root, self.plan, j)[0] for j in self.plan["runs"][1:]]
        summary = summarize(self.plan, roots)
        self.assertEqual(summary["valid"], 50)
        self.assertIsNone(summary["candidate"])
        self.assertEqual(summary["coincidence"], 1)
        self.assertEqual(summary["pairs"]["Early"]["success"]["a"], 10)

    def test_limit_and_tick_conflict(self):
        import shutil

        out = self.out
        src = out / "predictions/query-000.npz"
        agent = Controller(Config())
        x = np.zeros((50, 14))
        with (out / "decisions.jsonl").open("w") as log:
            for i in range(40):
                if i:
                    shutil.copyfile(src, src.with_name(f"query-{i:03d}.npz"))
                d = agent.commit(x[0], x[:15], agent.choose(x[0], x, 600 - i * 15), i == 39)
                d.update(action_start=i * 15, inference_ms=1, prediction_sha256=sha(src))
                log.write(json.dumps(d) + "\n")
        p = out / "complete.json"
        r = read(p)
        r.update(
            actions=600,
            queries=40,
            native_success=False,
            native_eval_success=False,
            stop_reason="native_step_limit",
            physics_ticks=600,
        )
        save(p, r)
        path = self.folder / "native-summary.json"
        (row,) = read(path)
        row.update(
            actions=600, queries=40, stop_reason="native_step_limit", official_check_success=False
        )
        save(path, [row])
        path = out / "physics.jsonl"
        frame = json.loads(path.read_text().splitlines()[0])
        path.write_text(
            "".join(
                json.dumps(
                    dict(
                        frame,
                        tick=i,
                        action_index=i - 1 if i else None,
                        query_index=(i - 1) // 15 if i else None,
                        native_success=(i == 250),
                    )
                )
                + "\n"
                for i in range(601)
            )
        )
        with self.assertRaisesRegex(ValueError, "first=250"):
            validate(self.folder, self.plan, self.job)
        path.write_text(path.read_text().replace('"native_success": true', '"native_success": false'))
        self.assertIs(validate(self.folder, self.plan, self.job)["success"], False)
        r["actions"] = 599
        row["actions"] = 599
        save(p, r)
        save(self.folder / "native-summary.json", [row])
        with self.assertRaisesRegex(ValueError, "invalid stop"):
            validate(self.folder, self.plan, self.job)

    def test_contact_semantics(self):
        from experiments.transfer_events.summarize_pairs import physics

        path = self.root / "ticks.jsonl"
        frames = []
        for tick in range(101):
            left = tick < 51
            frames.append(
                dict(
                    tick=tick,
                    native_success=False,
                    action_index=0,
                    query_index=0,
                    bilateral=[left, not left],
                    contacts=[],
                    support_contact=False,
                    lift_mm=30,
                )
            )

        def check():
            path.write_text("".join(json.dumps(frame) + "\n" for frame in frames))
            return physics(path, 0.004)[2:4]

        self.assertEqual(check(), (True, True))
        frames[77]["contacts"] = [dict(role=["left", "wrist"])]
        self.assertEqual(check(), (True, False))
        for f in frames:
            f["support_contact"] = True
        self.assertEqual(check(), (False, False))

    def test_stages_and_timeout_without_service(self):
        from experiments.transfer_events.pilot import Pilot

        pilot = object.__new__(Pilot)
        pilot.cfg = dict(stage="PILOT", seeds=[0, 3, 5], episode_s=1)
        pilot.left = Mock(return_value=1)
        pilot.records = {}
        for seed in (3, 5, 6, 2026122200):
            with self.assertRaises(ValueError):
                pilot.episode(seed)
        process = Mock()
        process.poll.return_value = 1
        handshake = Mock()
        with self.assertRaisesRegex(ValueError, "exited"):
            wait_ready(process, self.root, 1, handshake)
        handshake.assert_not_called()

    def test_detector_protocol(self):
        strict = build("D1", detector="strict")
        self.assertNotEqual(strict["config_sha256"], self.plan["config_sha256"])
        self.assertEqual(self.plan["protocol"]["detector"], "stable")
        with self.assertRaises(ValueError):
            build("D1", detector="wide")
        with self.assertRaises(ValueError):
            Controller(Config(detector="wide"))
        with self.assertRaises(ValueError):
            build("L", detector="typo")
        with self.assertRaises(ValueError):
            validate(self.folder, strict, strict["runs"][0])
        p = self.out / "decisions.jsonl"
        entry = read(p)
        p.write_text(json.dumps(dict(entry, detector="slow3")) + "\n")
        with self.assertRaisesRegex(ValueError, "prefix mismatch"):
            validate(self.folder, self.plan, self.job)
        # Legacy receipts without an explicit detector must replay under strict.
        del strict["protocol"]["detector"]
        strict["config_sha256"] = digest(strict["protocol"])
        verify_plan(strict)
        cfg = self.folder / "config.json"
        save(cfg, dict(read(cfg), protocol=strict["protocol"], config_sha256=strict["config_sha256"]))
        del entry["detector"]
        p.write_text(json.dumps(entry) + "\n")
        self.assertTrue(validate(self.folder, strict, strict["runs"][0])["success"])

    def test_pilot_plan_and_cli_detector_guards(self):
        cfg = read(ROOT / "experiments/transfer_events/configs/pilot.example.json")
        self.assertEqual(cfg["detector"], "stable")
        self.assertEqual(pilot_detector({}), "stable")
        self.assertEqual(pilot_detector({"detector": "strict"}), "strict")
        self.assertEqual(pilot_detector({"detector": "slow3"}), "slow3")
        with self.assertRaises(ValueError):
            pilot_detector({"detector": "wide"})
        with self.assertRaises(ValueError):
            freeze_inputs("D1", detector="wide")
        with self.assertRaisesRegex(ValueError, "missing frozen detector"):
            protocol_detector({"split": "D2"})
        with self.assertRaisesRegex(ValueError, "missing frozen detector"):
            protocol_detector({"split": "H"})
        self.assertEqual(protocol_detector({"split": "L"}), "strict")
        self.assertEqual(protocol_detector({"split": "D1"}), "strict")
        proc = subprocess.run(
            [
                __import__("sys").executable,
                "-B",
                ROOT / "scripts/plan_transfer_runs.py",
                "--split",
                "D1",
                "--detector",
                "wide",
                "--out",
                self.root / "bad.json",
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse((self.root / "bad.json").exists())

    def test_cross_block_drift_receipt_replay(self):
        for detector, drift_arm, drift_grip, expected_reason, expected_k in [
            ("stable", 1e-5, 1e-5, "event", 1),
            ("stable", 1e-3, 0.0, "event", 1),
            ("slow3", 1e-3, 0.0, "event", 1),
            ("strict", 1e-5, 1e-5, "state_mismatch", 15),
        ]:
            with self.subTest(detector=detector, drift_arm=drift_arm, drift_grip=drift_grip):
                plan = build("D1", detector=detector)
                job = next(j for j in plan["runs"] if j["method"] == "Early")
                folder, out = fixture(self.root / f"{detector}-{int(drift_arm * 1e6)}", plan, job)
                q0_actions = np.zeros((50, 14))
                q0_actions[:14, 13] = 0.4
                q0_actions[14:, 13] = 0.01
                q0_actions[:, 6] = 0.01
                q0_state = np.zeros(14)
                q0_state[13] = 0.4
                q0_state[6] = 0.01

                q1_full = case(1, 9)
                q1_full[:, 6] = np.minimum(1, q1_full[:, 6] + 0.01)
                q1_full[:, 13] = 0.01
                q1_state = q0_actions[14].copy()
                q1_state[list(ARM_INDICES)] += drift_arm
                q1_state[[6, 13]] += drift_grip
                q1_actions = q1_full[1:].copy()

                img = np.zeros((240, 320, 3), np.uint8)
                img[1] = 1
                pred = out / "predictions"
                p0 = pred / "query-000.npz"
                p1 = pred / "query-001.npz"
                np.savez_compressed(
                    p0, state=q0_state, actions=q0_actions, **{k: img + i for i, k in enumerate(CAMERAS)}
                )
                np.savez_compressed(
                    p1, state=q1_state, actions=q1_actions, **{k: img + i for i, k in enumerate(CAMERAS)}
                )
                setup = read(out / "setup.json")
                setup["initial_drive"] = q0_state.tolist()
                save(out / "setup.json", setup)

                agent = Controller(Config("Early", detector=detector))
                d0_dec = agent.choose(q0_state, q0_actions, 600)
                r0 = agent.commit(q0_state, q0_actions[: d0_dec.k], d0_dec, False)
                r0.update(action_start=0, inference_ms=1, prediction_sha256=sha(p0))
                self.assertEqual(agent.history.query_index, 1)

                d1_dec = agent.choose(q1_state, q1_actions, 600 - d0_dec.k)
                self.assertEqual((d1_dec.reason, d1_dec.k), (expected_reason, expected_k))
                r1 = agent.commit(q1_state, q1_actions[: d1_dec.k], d1_dec, False)
                r1.update(action_start=d0_dec.k, inference_ms=1, prediction_sha256=sha(p1))
                self.assertEqual(r1["query_index"], 1)

                q2_state = q1_actions[d1_dec.k - 1].copy()
                q2_actions = np.zeros((50, 14))
                p2 = pred / "query-002.npz"
                np.savez_compressed(
                    p2, state=q2_state, actions=q2_actions, **{k: img + i for i, k in enumerate(CAMERAS)}
                )
                d2_dec = agent.choose(q2_state, q2_actions, 600 - d0_dec.k - d1_dec.k)
                r2 = agent.commit(q2_state, q2_actions[:2], d2_dec, True)
                r2.update(action_start=d0_dec.k + d1_dec.k, inference_ms=1, prediction_sha256=sha(p2))
                self.assertEqual(r2["query_index"], 2)
                total_actions = d0_dec.k + d1_dec.k + 2
                (out / "decisions.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in (r0, r1, r2))
                )

                frames = []
                for tick in range(total_actions + 1):
                    act = tick - 1 if tick else None
                    if tick == 0:
                        qidx = None
                    elif act < d0_dec.k:
                        qidx = 0
                    elif act < d0_dec.k + d1_dec.k:
                        qidx = 1
                    else:
                        qidx = 2
                    frames.append(
                        dict(
                            tick=tick,
                            action_index=act,
                            query_index=qidx,
                            native_success=tick == total_actions,
                            bilateral=[False, False],
                            contacts=[],
                            support_contact=True,
                            lift_mm=0,
                            drive=q0_state.tolist(),
                            box_functional_point=[0] * 3,
                            target_functional_point=[0] * 3,
                        )
                    )
                (out / "physics.jsonl").write_text("".join(json.dumps(f) + "\n" for f in frames))
                comp = read(out / "complete.json")
                comp.update(actions=total_actions, queries=3, physics_ticks=total_actions)
                save(out / "complete.json", comp)
                (row,) = read(folder / "native-summary.json")
                row.update(actions=total_actions, queries=3)
                save(folder / "native-summary.json", [row])

                receipt = validate(folder, plan, job)
                self.assertTrue(receipt["success"])
                if expected_reason == "event":
                    self.assertEqual(receipt["intervention"], [1, 1])
                    self.assertEqual(d2_dec.reason, "used")
                else:
                    self.assertIsNone(receipt["intervention"])

    def test_l_stage_guard_resolve_probe_and_finish(self):
        tpl = read(ROOT / "experiments/transfer_events/configs/pilot.example.json")
        store = self.root / "l_store"
        tpl.update(
            cu_rate=10,
            reserve_s=60,
            episode_s=300,
            disk_gib=10,
            operator="tester",
            dedicated=True,
            sources=["approved"],
            store=str(store),
            run_id="l_stage_test",
            image="colab-g4",
        )
        approval = self.root / "approval.json"
        save(approval, tpl)

        # 3-parameter one-click resolution for stage="L" auto-expands all 10 L seeds & budget
        cfg = resolve_session_config(True, "L", 30, 0, approval_path=approval)
        self.assertEqual(cfg["seeds"], L_SEEDS)
        self.assertEqual(cfg["max_runs"], 10)
        self.assertAlmostEqual(cfg["max_minutes"], 180.0)
        self.assertEqual(cfg["detector"], "stable")
        self.assertGreater(guard(cfg), cfg["reserve_s"])
        # Idempotent under repeated step() re-check with reference=cfg
        self.assertEqual(resolve_session_config(True, "L", 30, 0, approval_path=approval, reference=cfg), cfg)
        # Disallowed stages and tampered explicit approval remain blocked
        with self.assertRaises(ValueError):
            resolve_session_config(True, "H", 30, 0, approval_path=approval)
        with self.assertRaises(ValueError):
            guard({**cfg, "seeds": list(reversed(L_SEEDS))})
        explicit = dict(cfg, max_cu=20, max_minutes=120)
        save(approval, explicit)
        with self.assertRaisesRegex(ValueError, "授权不匹配"):
            resolve_session_config(True, "L", 30, 0, approval_path=approval)

        # Automated probe verifier
        probe_root = self.root / "probe_check"
        (probe_root / "probe").mkdir(parents=True)
        save(probe_root / "jax.json", dict(backend="gpu", device="RTX PRO 6000"))
        save(
            probe_root / "probe/cameras.json",
            {k: dict(std=12.5, black=0.01) for k in CAMERAS},
        )
        save(probe_root / "probe/complete.json", dict(status="probe_only", physics_ticks=50))
        (probe_root / "probe/head.mp4").write_bytes(b"0000ftyp_probe")
        self.assertTrue(verify_probe(probe_root))
        save(probe_root / "jax.json", dict(backend="cpu", device="cpu"))
        with self.assertRaises(ValueError):
            verify_probe(probe_root)

        # Pilot.finish() automatically runs summarize_pairs + audit_l_stage_predictions & copies reports
        run_root = self.root / "l_run_root"
        plan = build("L", detector="stable")
        job0 = plan["runs"][0]
        folder0, _ = fixture(run_root / "L", plan, job0)
        # Ensure L/F15/<attempt> layout matches Pilot.episode
        rec0 = validate(folder0, plan, job0)

        pilot = object.__new__(Pilot)
        pilot.cfg = cfg
        pilot.plan = plan
        pilot.root = run_root
        pilot.store = store / cfg["run_id"]
        pilot.store.mkdir(parents=True, exist_ok=True)
        pilot.process = None
        pilot.monitor = None
        pilot.closed = False
        pilot.timer = Mock()
        pilot.records = {0: rec0}
        pilot.discrepancies = {}
        pilot.report_paths = {}

        reports = pilot.finish()
        for key in ("plan", "summary", "diagnostics_json", "diagnostics_md", "pilot_report"):
            self.assertTrue(Path(reports[key]).is_file(), key)
        for name in (
            "pilot_report.md",
            "L-plan.json",
            "l_stage_summary.json",
            "l_stage_diagnostics.json",
            "l_stage_diagnostics.md",
        ):
            self.assertTrue((pilot.store / "reports" / name).is_file(), name)
        diag = read(pilot.store / "reports/l_stage_diagnostics.json")
        self.assertEqual(diag["episodes_count"], 1)
        self.assertEqual(diag["seeds"], [0])

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.transfer_events.common import FINAL, ROOT, read, save, sha
from experiments.transfer_events.plan import build
from experiments.transfer_events.policies import ARM_INDICES, Config
from experiments.transfer_events.run_episode import Controller
from experiments.transfer_events.summarize_pairs import CAMERAS
from scripts.audit_l_stage_predictions import audit_l_stage, render_markdown, write_diagnostics
from scripts.compare_transfer_detectors import case


def _make_episode(run_root, plan, seed, queries_data, *, success=True, phys_right_act=6, phys_rel_act=12):
    folder = run_root / "L" / "F15" / f"L-F15-{seed}-test-00001"
    out = folder / "native" / f"seed-{seed}"
    pred = out / "predictions"
    pred.mkdir(parents=True)
    (folder / "service").mkdir()
    save(
        folder / "config.json",
        dict(
            method="F15",
            seed=seed,
            attempt=1,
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
            wall_seconds=1.5,
            git_sha="a" * 40,
            environment_sha256="b" * 64,
            patch_sha256="c" * 64,
        ),
    )
    model = dict(
        weights="EMA",
        format="safetensors",
        ema_decay=0.99,
        denoise_steps=10,
        norm_stats=read(FINAL / "norm_stats.json"),
    )
    save(folder / "service/model.json", model)
    save(out / "model.json", model)
    (out / "head.mp4").write_bytes(b"0000ftyp_fixture")
    ref = read(FINAL / "native-setup-seed0.json")
    init_state = queries_data[0][0]
    save(
        out / "setup.json",
        dict(
            source_sha256=ref["source_sha256"],
            native_step_limit=600,
            dt=0.004,
            initial_block_pose=[0] * 7,
            initial_target_pose=[1] * 7,
            initial_qpos=[[0] * 7] * 2,
            initial_drive=init_state.tolist(),
            settings=dict(
                camera=ref["settings"]["camera"],
                domain_randomization=ref["settings"]["domain_randomization"],
                task_name="handover_block",
                task_config="demo_clean",
                embodiment=["ARX-X5"] * 2,
                embodiment_dis=0.6,
            ),
        ),
    )

    img = np.zeros((240, 320, 3), np.uint8)
    img[1] = 1
    agent = Controller(Config("F15", detector="stable"))
    decisions = []
    start = 0
    for q_idx, (state, actions, k_exec) in enumerate(queries_data):
        p = pred / f"query-{q_idx:03d}.npz"
        np.savez_compressed(p, state=state, actions=actions, **{k: img + i for i, k in enumerate(CAMERAS)})
        dec = agent.choose(state, actions, 600 - start)
        terminal = q_idx == len(queries_data) - 1
        rec = agent.commit(state, actions[:k_exec], dec, terminal)
        rec.update(action_start=start, inference_ms=10.0, prediction_sha256=sha(p))
        decisions.append(rec)
        start += k_exec
    (out / "decisions.jsonl").write_text("".join(json.dumps(d) + "\n" for d in decisions))

    # Build physics frames: 6 ticks per action so 0.2s (50 ticks) grasp/transfer can trigger cleanly.
    ticks_per_action = 6
    frames = [
        dict(
            tick=0,
            action_index=None,
            query_index=None,
            native_success=False,
            bilateral=[False, False],
            contacts=[],
            support_contact=True,
            lift_mm=0.0,
            drive=init_state.tolist(),
            box_functional_point=[0] * 3,
            target_functional_point=[0] * 3,
        )
    ]
    action_to_q = [i for i, d in enumerate(decisions) for _ in range(d["k_executed"])]
    tick = 0
    for act, q_idx in enumerate(action_to_q):
        for sub in range(ticks_per_action):
            tick += 1
            left_bi = act < phys_rel_act
            right_bi = act >= phys_right_act
            contacts = []
            if left_bi:
                contacts.append(dict(role=["left", "finger"], impulse=1.0))
            if right_bi:
                contacts.append(dict(role=["right", "finger"], impulse=1.0))
            is_last = act == len(action_to_q) - 1 and sub == ticks_per_action - 1
            frames.append(
                dict(
                    tick=tick,
                    action_index=act,
                    query_index=q_idx,
                    native_success=bool(success and is_last),
                    bilateral=[left_bi, right_bi],
                    contacts=contacts,
                    support_contact=False,
                    lift_mm=120.0,
                    drive=init_state.tolist(),
                    box_functional_point=[0] * 3,
                    target_functional_point=[0] * 3,
                )
            )
    (out / "physics.jsonl").write_text("".join(json.dumps(f) + "\n" for f in frames))
    total_actions = len(action_to_q)
    comp = dict(
        status="finished",
        seed=seed,
        method="F15",
        actions=total_actions,
        queries=len(decisions),
        grasped=True,
        transferred_to_right=bool(success),
        native_success=bool(success),
        native_eval_success=bool(success),
        stop_reason="official_success" if success else "native_step_limit",
        physics_ticks=tick,
    )
    save(out / "complete.json", comp)
    save(
        folder / "native-summary.json",
        [
            dict(
                model="native",
                seed=seed,
                status="finished",
                actions=total_actions,
                queries=len(decisions),
                grasped=True,
                transferred_to_right=bool(success),
                official_check_success=bool(success),
                stop_reason=comp["stop_reason"],
            )
        ],
    )
    return folder


class TestLStageDiagnostics(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = build("L", detector="stable")

    def _build_fixture_root(self):
        # Probe dir that must be ignored by discover_episodes
        probe = self.root / "probe"
        probe.mkdir()
        save(probe / "complete.json", dict(status="probe_only", seed=0))

        # Episode seed 0:
        # q0: noisy closed left (+/-0.00018), right open until row 15 where it closes to 0.01.
        q0_full = np.zeros((51, 14))
        q0_full[:, 6] = 0.012 + np.resize([-0.00018, 0.00018], 51)
        q0_full[:15, 13] = 0.4
        q0_full[15:, 13] = 0.01

        # q1: cross-block c=1, r=9 (span=8 -> Late == Mid), with 1e-3 arm residual & 1e-5 grip residual
        #     relative to q0_full[15] so strict hits state_mismatch while stable/slow3 succeed!
        q1_full = case(1, 9)
        q1_full[:, 6] = np.minimum(1.0, q1_full[:, 6] + q0_full[15, 6])
        q1_full[:, 13] = 0.01
        q1_state = q0_full[15].copy()
        q1_state[list(ARM_INDICES)] += 1e-3
        q1_state[[6, 13]] += 1e-5

        # q2: terminal post-transfer block continuing from q1_full[15]
        q2_state = q1_full[15].copy()
        q2_actions = np.zeros((50, 14))
        q2_actions[:, 6] = 0.9
        q2_actions[:, 13] = 0.01

        _make_episode(
            self.root,
            self.plan,
            0,
            [
                (q0_full[0], q0_full[1:], 15),
                (q1_state, q1_full[1:], 15),
                (q2_state, q2_actions, 10),
            ],
            success=True,
            phys_right_act=16,
            phys_rel_act=24,
        )

        # Episode seed 3:
        # q0: right gripper crossing inside +/-0.0005 crash band (0.0502 -> 0.0498 -> right_chatter)
        q3_0 = case(6, 12)
        q3_0[:, 6] = np.minimum(1.0, q3_0[:, 6] + 0.01)
        q3_0[:5, 13] = 0.0502
        q3_0[5:, 13] = 0.0498
        # q1: slow 3-row release (rise=0.0188/step at r=11 -> stable weak_rise, slow3 opportunity!)
        q3_1 = case(5, 11, rise=0.0188)
        q3_1[:, 6] = np.minimum(1.0, q3_1[:, 6] + 0.01)
        q3_1[:4, 13] = 0.4
        q3_1[4:, 13] = 0.01

        _make_episode(
            self.root,
            self.plan,
            3,
            [
                (q3_0[0], q3_0[1:], 15),
                (q3_1[0], q3_1[1:], 15),
            ],
            success=False,
            phys_right_act=20,
            phys_rel_act=26,
        )

    def test_audit_all_five_metrics_and_markdown(self):
        self._build_fixture_root()
        report, json_path, md_path = write_diagnostics(self.root, self.root / "out")
        self.assertTrue(json_path.is_file() and md_path.is_file())
        self.assertEqual(report["episodes_count"], 2)
        self.assertEqual(report["seeds"], [0, 3])

        # Metric 1: left steady jitter captured and bounded below DEADBAND
        m1 = report["metric1_left_jitter"]
        self.assertGreater(m1["adjacent_abs_diff"]["count"], 0)
        self.assertEqual(m1["adjacent_gt_deadband"], 0)

        # Metric 2: right crash band & shallow crossing captured
        m2 = report["metric2_right_threshold"]
        self.assertGreater(m2["rows_in_crash_band_5e4"], 0)
        self.assertGreaterEqual(m2["shallow_le_5e4"], 1)

        # Metric 3: inter-query residuals & strict vs stable state_mismatch
        m3 = report["metric3_inter_query_residuals"]
        self.assertEqual(m3["pairs_total"], 3)
        self.assertGreaterEqual(m3["cross_block_candidates"], 1)
        self.assertEqual(m3["arm_exceed_counts"]["gt_2e-3_atol"], 0)
        self.assertEqual(m3["state_mismatch_by_detector"]["strict"], 1)
        self.assertEqual(m3["state_mismatch_by_detector"]["stable"], 0)

        # Metric 4: shadow detector comparison
        # - strict triggers on q3_0 (no right_chatter veto) and hits state_mismatch on seed 0 q1
        # - stable rejects q3_0 (right_chatter) and recovers seed 0 cross-block q1
        # - slow3 additionally recovers slow 3-row release q3_1 on seed 3
        m4 = report["metric4_shadow_detectors"]["by_detector"]
        self.assertEqual(m4["strict"]["opportunity_queries"], 1)
        self.assertEqual(m4["stable"]["opportunity_queries"], 1)
        self.assertEqual(m4["stable"]["cross_block_opportunities"], 1)
        self.assertEqual(m4["stable"]["reasons"].get("right_chatter"), 1)
        self.assertEqual(m4["slow3"]["opportunity_queries"], 2)
        self.assertEqual(m4["slow3"]["episodes_with_opportunity"], 2)
        tr_stable = report["metric4_shadow_detectors"]["transitions_vs_strict"]["stable"]
        self.assertEqual(tr_stable.get("gained_over_strict"), 1)
        self.assertEqual(tr_stable.get("lost_vs_strict"), 1)

        # Metric 5: span, Late overlap, and physics alignment
        self.assertEqual(m4["stable"]["late_eq_mid"], 1)
        m5 = report["metric5_span_and_alignment"]
        self.assertEqual(m5["stable_opportunities_total"], 1)
        self.assertIsNotNone(m5["c_minus_right_bilateral"]["p50"])
        self.assertIsNotNone(m5["r_minus_left_release"]["p50"])

        md = render_markdown(report)
        for heading in (
            "## 1. 左爪闭合稳态抖动",
            "## 2. 右爪跨越 `0.05`",
            "## 3. 相邻查询分通道残差",
            "## 4. `strict` / `stable` / `slow3` / `C`",
            "## 5. 交接跨度 `r - c`",
        ):
            self.assertIn(heading, md)

    def test_cli_entry(self):
        self._build_fixture_root()
        out_dir = self.root / "cli_out"
        proc = subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts/audit_l_stage_predictions.py"), str(self.root), "--out", str(out_dir)],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("episodes=2", proc.stdout)
        self.assertTrue((out_dir / "l_stage_diagnostics.json").is_file())
        self.assertTrue((out_dir / "l_stage_diagnostics.md").is_file())
        self.assertEqual(audit_l_stage(self.root)["episodes_count"], 2)

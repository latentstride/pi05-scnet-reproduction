"""CPU-only unit tests for M1 baseline evaluation, M2 multi-sample rollouts, and preference export."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from experiments.closed_loop_rl.hard_seeds import DEFAULT_OUTPUT as DEFAULT_SUBSET
from experiments.closed_loop_rl.m1_baseline import build_m1_schedule, run_m1
from experiments.closed_loop_rl.m2_rollout import (
    DEFAULT_SAMPLING_PROFILES,
    build_m2_schedule,
    load_sampling_profiles,
    main as m2_main,
    run_m2,
    select_target_seeds,
    validate_preference_pairs,
)
from experiments.closed_loop_rl.rollout_episode import (
    ARM_INDICES,
    DEFAULT_NOISE_MODE,
    DEFAULT_WRIST_ROLL_SCALE,
    GRIPPER_INDICES,
    WRIST_ROLL_INDICES,
    SamplingSocketProxy,
    compute_query_offset,
    perturb_actions,
    transform_request,
)
from experiments.transfer_events.common import read, sha
from tests.test_closed_loop_rl import _synth_episode


def _write_synth_episode(native_out: Path, mode: str, *, seed: int, tgt_x: float = 0.21):
    frames, complete, setup = _synth_episode(mode, seed=seed, tgt_x=tgt_x)
    native_out.mkdir(parents=True, exist_ok=True)
    (native_out / "complete.json").write_text(json.dumps(complete))
    (native_out / "setup.json").write_text(json.dumps(setup))
    (native_out / "physics.jsonl").write_text("\n".join(json.dumps(f) for f in frames) + "\n")


class _JsonCodec:
    @staticmethod
    def packb(obj):
        def _conv(v):
            return v.tolist() if isinstance(v, np.ndarray) else v

        return json.dumps({k: _conv(v) for k, v in obj.items()}).encode()

    @staticmethod
    def unpackb(raw):
        return json.loads(raw.decode())


class _FakeSocket:
    def __init__(self, actions):
        self.sent = []
        self.actions = actions
        self.step = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def send(self, payload):
        self.sent.append(_JsonCodec.unpackb(payload))

    def recv(self, *args, **kwargs):
        self.step += 1
        if self.step == 1:
            return _JsonCodec.packb({"weights": "EMA"})
        return _JsonCodec.packb({"actions": self.actions})


def test_rollout_sampling_offset_noise_and_proxy():
    # Baseline maps to exact zero offset
    assert compute_query_offset(42, 0) == 0
    offsets = [compute_query_offset(p["policy_seed"], p["rollout_index"]) for p in DEFAULT_SAMPLING_PROFILES]
    assert len(set(offsets)) == len(offsets)
    assert all(10_000 <= off <= 2**31 for off in offsets)

    req = {"query_index": 7, "state": [0.0] * 14}
    shifted = transform_request(req, query_offset=offsets[0])
    assert shifted["query_index"] == 7 + offsets[0]
    assert req["query_index"] == 7  # original untouched

    base_actions = np.zeros((50, 14), dtype=np.float64)
    base_actions[:, 6] = 0.123
    base_actions[:, 13] = 0.456
    exact = perturb_actions(base_actions, rng=np.random.default_rng(1), action_noise_std=0.0)
    assert np.array_equal(exact, base_actions)

    noisy1 = perturb_actions(base_actions, rng=np.random.default_rng(99), action_noise_std=0.005)
    noisy2 = perturb_actions(base_actions, rng=np.random.default_rng(99), action_noise_std=0.005)
    assert np.array_equal(noisy1, noisy2)
    assert np.array_equal(noisy1[:, list(GRIPPER_INDICES)], base_actions[:, list(GRIPPER_INDICES)])
    assert float(np.std(noisy1[:, list(ARM_INDICES)])) > 0.001

    sock = _FakeSocket(base_actions)
    with SamplingSocketProxy(
        sock, codec=_JsonCodec, query_offset=offsets[0], action_noise_std=0.005, noise_seed=7
    ) as proxy:
        handshake = _JsonCodec.unpackb(proxy.recv())
        assert handshake == {"weights": "EMA"}
        proxy.send(_JsonCodec.packb({"query_index": 3, "state": [0.0] * 14}))
        assert sock.sent[0]["query_index"] == 3 + offsets[0]
        reply = _JsonCodec.unpackb(proxy.recv())
        arr = np.asarray(reply["actions"])
        assert np.array_equal(arr[:, list(GRIPPER_INDICES)], base_actions[:, list(GRIPPER_INDICES)])
        assert not np.array_equal(arr[:, list(ARM_INDICES)], base_actions[:, list(ARM_INDICES)])


def test_m1_schedule_resume_and_summary(tmp_path: Path):
    sched = build_m1_schedule("RL_TRAIN")
    assert len(sched["jobs"]) == 20
    assert sum(j["stratum"] == "far_placement" for j in sched["jobs"]) == 10
    assert sum(j["stratum"] == "edge_pose" for j in sched["jobs"]) == 10
    assert all(j["policy_seed"] == 42 and j["action_noise_std"] == 0.0 for j in sched["jobs"])
    assert build_m1_schedule("RL_TRAIN")["schedule_sha256"] == sched["schedule_sha256"]

    # Deterministic synthetic outcome map across the 20 RL_TRAIN seeds:
    # 12 clean_success, 3 borderline_success, 3 far_x_undershoot, 2 pre_approach_collision.
    mode_by_ord = (
        ["clean_success"] * 6
        + ["borderline_success"] * 2
        + ["far_x_undershoot"] * 2
        + ["clean_success"] * 6
        + ["borderline_success"] * 1
        + ["far_x_undershoot"] * 1
        + ["pre_approach_collision"] * 2
    )
    assert len(mode_by_ord) == 20
    mode_by_seed = {j["scene_seed"]: mode_by_ord[j["ordinal"]] for j in sched["jobs"]}

    calls = []

    def fake_runner(job, native_out):
        calls.append(job["job_id"])
        _write_synth_episode(
            native_out,
            mode_by_seed[job["scene_seed"]],
            seed=job["scene_seed"],
            tgt_x=job["tgt_x"],
        )

    out_root = tmp_path / "m1_run"
    # Pass 1: run first 7 episodes only
    part = run_m1(out_root, split="RL_TRAIN", runner=fake_runner, max_episodes=7)
    assert part["completed"] == 7
    assert len(part["missing_seeds"]) == 13
    assert len(calls) == 7

    # Plant an interrupted/incomplete directory for job #7 (no done.json)
    interrupted_job = sched["jobs"][7]
    broken_dir = out_root / "episodes" / interrupted_job["job_id"] / "native" / f"seed-{interrupted_job['scene_seed']}"
    broken_dir.mkdir(parents=True)
    (broken_dir / "partial.tmp").write_text("crashed mid-episode")

    # Pass 2: resume remaining 13 episodes -> first 7 skipped, broken #7 cleaned & re-run
    full = run_m1(out_root, split="RL_TRAIN", runner=fake_runner, resume=True)
    assert len(calls) == 20
    assert len(set(calls)) == 20
    assert full["completed"] == 20
    assert full["missing_seeds"] == []

    ov = full["overall"]
    assert ov["success_count"] == 15
    assert ov["success_rate"] == pytest.approx(0.75)
    assert ov["far_x_undershoot_count"] == 3
    assert ov["far_x_undershoot_rate"] == pytest.approx(0.15)
    assert ov["pre_approach_collision_count"] == 2
    assert ov["pre_approach_collision_rate"] == pytest.approx(0.10)
    assert ov["borderline_success_count"] == 3
    assert len(full["m2_candidate_seeds"]) == 8  # 5 failures + 3 borderline
    assert full["gate"]["complete"] is True
    assert full["gate"]["proceed_to_m2"] is True

    # Artifacts written and parseable
    assert (out_root / "m1_summary.json").is_file()
    assert (out_root / "m1_report.md").is_file()
    lines = (out_root / "m1_records.jsonl").read_text().splitlines()
    assert len(lines) == 20

    # Pass 3: full resume should invoke runner 0 additional times
    run_m1(out_root, split="RL_TRAIN", runner=fake_runner, resume=True)
    assert len(calls) == 20


def test_m2_leakage_guard_resume_and_preference_pairs(tmp_path: Path):
    subset = read(DEFAULT_SUBSET)
    train_seeds = subset["splits"]["RL_TRAIN"]
    val_seeds = subset["splits"]["RL_VAL"]

    # Anti-leakage guard: RL_VAL or H seeds must be rejected
    with pytest.raises(ValueError, match="leakage guard"):
        build_m2_schedule([val_seeds[0]])
    with pytest.raises(ValueError, match="leakage guard"):
        build_m2_schedule([2026122200])

    # Run a compact M1 over RL_TRAIN via mock, then feed directly into M2 target selector
    s_far_fail, s_col_fail, s_border = train_seeds[0], train_seeds[10], train_seeds[1]
    m1_modes = {s: "clean_success" for s in train_seeds}
    m1_modes[s_far_fail] = "far_x_undershoot"
    m1_modes[s_col_fail] = "pre_approach_collision"
    m1_modes[s_border] = "borderline_success"

    m1_root = tmp_path / "m1"
    run_m1(
        m1_root,
        split="RL_TRAIN",
        runner=lambda job, out: _write_synth_episode(out, m1_modes[job["scene_seed"]], seed=job["scene_seed"]),
    )
    selected = select_target_seeds(m1_root / "m1_records.jsonl", include_borderline=True, max_seeds=10)
    # Failed seeds must precede borderline seed; clean_success excluded
    assert set(selected) == {s_far_fail, s_col_fail, s_border}
    assert selected[2] == s_border
    assert selected[0] == s_col_fail  # lowest reward (0.28) comes first

    profiles = DEFAULT_SAMPLING_PROFILES[:3]  # 3 seeds x 3 profiles = 9 M2 rollouts
    m2_sched = build_m2_schedule(selected, profiles=profiles)
    assert len(m2_sched["jobs"]) == 9

    calls = []

    def m2_runner(job, native_out):
        calls.append(job["job_id"])
        seed = job["scene_seed"]
        ri = job["rollout_index"]
        # Make rollout 1 succeed cleanly, rollout 2 borderline, rollout 3 repeat failure
        if ri == 1:
            mode = "clean_success"
        elif ri == 2:
            mode = "borderline_success"
        else:
            mode = m1_modes[seed]
        _write_synth_episode(native_out, mode, seed=seed)

    m2_root = tmp_path / "m2"
    # Run first 4 rollouts, interrupt, then resume remaining 5
    part = run_m2(
        m2_root,
        schedule=m2_sched,
        m1_records=m1_root / "m1_records.jsonl",
        runner=m2_runner,
        max_episodes=4,
    )
    assert part["completed_m2_rollouts"] == 4
    assert len(calls) == 4

    # Plant incomplete rollout directory for job #4 (no done.json)
    broken_job = m2_sched["jobs"][4]
    broken = m2_root / "episodes" / broken_job["job_id"] / "native" / f"seed-{broken_job['scene_seed']}"
    broken.mkdir(parents=True)
    (broken / "partial.tmp").write_text("interrupted")

    summary = run_m2(
        m2_root,
        schedule=m2_sched,
        m1_records=m1_root / "m1_records.jsonl",
        runner=m2_runner,
        resume=True,
        min_margin=0.4,
    )
    assert len(calls) == 9
    assert len(set(calls)) == 9
    assert summary["completed_m2_rollouts"] == 9
    assert summary["total_records_with_baseline"] == 12  # 3 M1 baselines + 9 M2 rollouts
    assert set(summary["recovered_seeds"]) == {s_far_fail, s_col_fail, s_border}

    # Validate exported preference_pairs.jsonl on disk
    pairs_path = m2_root / "preference_pairs.jsonl"
    assert pairs_path.is_file()
    assert summary["pairs_sha256"] == sha(pairs_path)
    pairs = [json.loads(line) for line in pairs_path.read_text().splitlines() if line.strip()]
    assert len(pairs) == summary["pairs_total"] and len(pairs) >= 6
    assert validate_preference_pairs(pairs, allowed_seeds=train_seeds, min_margin=0.4) is True

    types = {p["pair_type"] for p in pairs}
    assert "success_over_far_x_undershoot" in types
    assert "success_over_pre_approach_collision" in types
    assert summary["gate"]["covers_far_x_undershoot"] is True
    assert summary["gate"]["covers_pre_approach_collision"] is True

    # Validate fails on leaked RL_VAL seed or inverted success/failure pair
    bad_leak = [dict(pairs[0], seed=val_seeds[0])]
    with pytest.raises(ValueError, match="outside allowed RL_TRAIN"):
        validate_preference_pairs(bad_leak, allowed_seeds=train_seeds, min_margin=0.4)

    inverted = [
        dict(
            pairs[0],
            chosen=dict(pairs[0]["chosen"], native_success=False),
            rejected=dict(pairs[0]["rejected"], native_success=True),
        )
    ]
    with pytest.raises(ValueError, match="invariant violation"):
        validate_preference_pairs(inverted, allowed_seeds=train_seeds, min_margin=0.4)


def test_chunk_coherent_noise_constancy_wrist_scale_and_gripper_invariance():
    base_actions = np.linspace(-0.5, 0.5, 50 * 14, dtype=np.float64).reshape(50, 14)
    base_actions[:, 6] = 0.25
    base_actions[:, 13] = 0.75

    # Exact chunk-coherent constancy across all 50 rows and deterministic 0.25x wrist-roll scaling
    full_scale = perturb_actions(
        base_actions,
        rng=np.random.default_rng(12345),
        action_noise_std=0.018,
        noise_mode="chunk_coherent",
        wrist_roll_scale=1.0,
    )
    scaled = perturb_actions(
        base_actions,
        rng=np.random.default_rng(12345),
        action_noise_std=0.018,
        noise_mode=DEFAULT_NOISE_MODE,
        wrist_roll_scale=DEFAULT_WRIST_ROLL_SCALE,
    )
    delta_full = full_scale - base_actions
    delta_scaled = scaled - base_actions

    # 1. Grippers 6, 13 are strictly untouched (exact zero delta)
    assert np.array_equal(scaled[:, list(GRIPPER_INDICES)], base_actions[:, list(GRIPPER_INDICES)])
    assert np.all(delta_scaled[:, list(GRIPPER_INDICES)] == 0.0)

    # 2. Constant offset across all 50 rows within each H50 chunk (zero temporal sawtooth jitter)
    for col in ARM_INDICES:
        assert np.allclose(delta_scaled[:, col], delta_scaled[0, col], atol=1e-15, rtol=0.0)
        assert np.max(np.abs(np.diff(delta_scaled[:, col]))) < 1e-14

    # 3. Exact 0.25x scaling on wrist-roll channels (5, 12); 1.0x on all other arm joints
    for col in WRIST_ROLL_INDICES:
        assert np.allclose(delta_scaled[:, col], 0.25 * delta_full[:, col], atol=1e-15, rtol=0.0)
    non_wrist_arms = [c for c in ARM_INDICES if c not in WRIST_ROLL_INDICES]
    for col in non_wrist_arms:
        assert np.allclose(delta_scaled[:, col], delta_full[:, col], atol=1e-15, rtol=0.0)

    # 4. Statistical verification across 2,000 chunks: wrist-roll std ~= 0.25 * arm std
    rng = np.random.default_rng(2026)
    zeros = np.zeros((50, 14), dtype=np.float64)
    samples = np.stack(
        [perturb_actions(zeros, rng=rng, action_noise_std=0.02)[0] for _ in range(2000)],
        axis=0,
    )
    wrist_std = float(np.std(samples[:, list(WRIST_ROLL_INDICES)]))
    other_std = float(np.std(samples[:, non_wrist_arms]))
    ratio = wrist_std / other_std
    assert 0.22 <= ratio <= 0.28
    assert np.all(samples[:, list(GRIPPER_INDICES)] == 0.0)

    # 5. Proxy passes chunk-coherent offsets and keeps grippers exact across multiple replies
    sock = _FakeSocket(base_actions)
    with SamplingSocketProxy(
        sock,
        codec=_JsonCodec,
        query_offset=compute_query_offset(404, 4),
        action_noise_std=0.018,
        noise_seed=77,
        noise_mode="chunk_coherent",
        wrist_roll_scale=0.25,
    ) as proxy:
        _ = proxy.recv()  # handshake
        r1 = np.asarray(_JsonCodec.unpackb(proxy.recv())["actions"])
        r2 = np.asarray(_JsonCodec.unpackb(proxy.recv())["actions"])
        d1 = r1 - base_actions
        d2 = r2 - base_actions
        assert np.array_equal(r1[:, list(GRIPPER_INDICES)], base_actions[:, list(GRIPPER_INDICES)])
        assert np.array_equal(r2[:, list(GRIPPER_INDICES)], base_actions[:, list(GRIPPER_INDICES)])
        assert np.allclose(d1, d1[0:1, :], atol=1e-12)
        assert np.allclose(d2, d2[0:1, :], atol=1e-12)
        assert not np.allclose(d1[0, list(ARM_INDICES)], d2[0, list(ARM_INDICES)])


def test_m2_custom_k4_profiles_atomic_writes_timeout_guard_and_true_success_split(tmp_path: Path):
    subset = read(DEFAULT_SUBSET)
    train_seeds = subset["splits"]["RL_TRAIN"]
    stage2a_profiles = [
        dict(rollout_index=1, policy_seed=101, action_noise_std=0.0, label="diff_seed_101"),
        dict(rollout_index=2, policy_seed=202, action_noise_std=0.0, label="diff_seed_202"),
        dict(rollout_index=3, policy_seed=303, action_noise_std=0.010, label="diff_303_coherent10e3"),
        dict(rollout_index=4, policy_seed=404, action_noise_std=0.018, label="diff_404_coherent18e3"),
    ]

    # Verify load_sampling_profiles from inline JSON, file path, and @path
    assert load_sampling_profiles(json.dumps(stage2a_profiles)) == stage2a_profiles
    prof_file = tmp_path / "profiles_k4.json"
    prof_file.write_text(json.dumps({"profiles": stage2a_profiles}))
    assert load_sampling_profiles(prof_file) == stage2a_profiles
    assert load_sampling_profiles("@" + str(prof_file)) == stage2a_profiles

    # Verify CLI --profiles-json --dry-run writes 2 seeds x 4 profiles = 8 jobs atomically
    s_col, s_far = train_seeds[10], train_seeds[14]
    cli_out = tmp_path / "cli_dry"
    m2_main(
        [
            "--output-root",
            str(cli_out),
            "--seeds",
            str(s_col),
            str(s_far),
            "--profiles-json",
            json.dumps(stage2a_profiles),
            "--dry-run",
        ]
    )
    cli_sched = read(cli_out / "m2_schedule.json")
    assert len(cli_sched["jobs"]) == 8
    assert cli_sched["noise_mode"] == "chunk_coherent"
    assert cli_sched["wrist_roll_scale"] == pytest.approx(0.25)
    assert all(j["noise_mode"] == "chunk_coherent" and j["wrist_roll_scale"] == pytest.approx(0.25) for j in cli_sched["jobs"])
    assert not list(cli_out.glob("*.tmp"))

    # Test 1: failure_over_failure ONLY must NOT inflate true_success metrics or dual-target coverage
    m1_fail_only = [
        dict(
            seed=s_col,
            rollout_id=f"m1-seed-{s_col}",
            native_success=False,
            outcome_class="pre_approach_collision",
            total_reward=0.5,
            dx_mm=-450.0,
            dy_mm=-80.0,
            dz_mm=24.0,
            pre_approach_collision=True,
        ),
        dict(
            seed=s_far,
            rollout_id=f"m1-seed-{s_far}",
            native_success=False,
            outcome_class="far_x_undershoot",
            total_reward=4.55,
            dx_mm=-35.0,
            dy_mm=12.0,
            dz_mm=0.1,
            pre_approach_collision=False,
        ),
    ]
    sched = build_m2_schedule([s_col, s_far], profiles=stage2a_profiles)

    def fail_only_and_timeout_runner(job, native_out):
        if job["scene_seed"] == s_col and job["rollout_index"] == 1:
            # Avoids collision but still fails with far_x_undershoot (R ~ 4.55 vs M1 R=0.50 -> ΔR ~ 4.05)
            _write_synth_episode(native_out, "far_x_undershoot", seed=job["scene_seed"])
        elif job["scene_seed"] == s_col and job["rollout_index"] == 2:
            # Simulate a 420s subprocess timeout: must NOT abort the batch or lose summary!
            raise subprocess.TimeoutExpired(cmd=["rollout_episode"], timeout=420)
        elif job["scene_seed"] == s_far and job["rollout_index"] == 3:
            raise RuntimeError("simulated transient renderer error")
        else:
            mode = "pre_approach_collision" if job["scene_seed"] == s_col else "far_x_undershoot"
            _write_synth_episode(native_out, mode, seed=job["scene_seed"])

    out_fail = tmp_path / "m2_fail_only"
    sum_fail = run_m2(
        out_fail,
        schedule=sched,
        m1_records=m1_fail_only,
        runner=fail_only_and_timeout_runner,
    )
    # Batch survived both timeout and RuntimeError and flushed complete atomic summary
    assert sum_fail["completed_m2_rollouts"] == 6
    assert sum_fail["failed_m2_rollouts"] == 2
    assert {f["status"] for f in sum_fail["failed_jobs"]} == {"timeout", "error"}
    assert (out_fail / "m2_summary.json").is_file()
    assert (out_fail / "m2_report.md").is_file()
    assert not list(out_fail.rglob("*.tmp"))

    # Verify done.json records noise_mode and wrist_roll_scale, and failed.json exists for failed jobs
    done_marker = read(out_fail / "episodes" / f"m2-seed-{s_col}-r01-ps101" / "done.json")
    assert done_marker["noise_mode"] == "chunk_coherent"
    assert done_marker["wrist_roll_scale"] == pytest.approx(0.25)
    failed_timeout = read(out_fail / "episodes" / f"m2-seed-{s_col}-r02-ps202" / "failed.json")
    assert failed_timeout["status"] == "timeout"
    assert not (out_fail / "episodes" / f"m2-seed-{s_col}-r02-ps202" / "done.json").exists()

    # Critical anti-inflation assertion: failure_over_failure pairs exist, yet true_success metrics are 0 / False!
    assert sum_fail["pairs_total"] >= 1
    assert sum_fail["high_margin_pairs_ge_1_5"] >= 1
    assert sum_fail["failure_over_failure_pair_count"] == sum_fail["pairs_total"]
    assert sum_fail["true_success_pair_count"] == 0
    assert sum_fail["true_success_high_margin_ge_1_5"] == 0
    assert sum_fail["true_success_covers_collision"] is False
    assert sum_fail["true_success_covers_far"] is False
    assert sum_fail["gate"]["covers_pre_approach_collision"] is False
    assert sum_fail["gate"]["covers_far_x_undershoot"] is False
    assert sum_fail["gate"]["ready_for_m3"] is False

    # Test 2: Resume retries ONLY the 2 failed jobs; when both succeed, true_success dual-target coverage flips True!
    retried = []

    def recovery_runner(job, native_out):
        retried.append(job["job_id"])
        _write_synth_episode(native_out, "clean_success", seed=job["scene_seed"])

    sum_rec = run_m2(
        out_fail,
        schedule=sched,
        m1_records=m1_fail_only,
        runner=recovery_runner,
        resume=True,
    )
    assert len(retried) == 2
    assert sum_rec["completed_m2_rollouts"] == 8
    assert sum_rec["failed_m2_rollouts"] == 0
    assert sum_rec["true_success_pair_count"] >= 2
    assert sum_rec["true_success_covers_collision"] is True
    assert sum_rec["true_success_covers_far"] is True
    assert sum_rec["failure_over_failure_pair_count"] >= 1
    assert sum_rec["true_success_pair_count"] + sum_rec["failure_over_failure_pair_count"] == sum_rec["pairs_total"]
    assert len(sum_rec["by_profile"]) == 4

    # Test 3: on_job_end early-stop callback halts cleanly after 2 jobs and flushes summary
    stop_out = tmp_path / "m2_early_stop"
    seen_cb = []

    def stop_after_two(job, rec, fail_entry, flush_fn):
        seen_cb.append(job["job_id"])
        if len(seen_cb) >= 2:
            flush_fn()
            return False
        return True

    sum_stop = run_m2(
        stop_out,
        schedule=sched,
        m1_records=m1_fail_only,
        runner=lambda job, out: _write_synth_episode(out, "far_x_undershoot", seed=job["scene_seed"]),
        on_job_end=stop_after_two,
    )
    assert len(seen_cb) == 2
    assert sum_stop["completed_m2_rollouts"] == 2
    assert (stop_out / "m2_summary.json").is_file()

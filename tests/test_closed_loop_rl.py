"""CPU-only unit tests for closed-loop post-training scaffolding (hard_seeds & reward)."""

import json
import math
from pathlib import Path

import pytest

from experiments.closed_loop_rl.hard_seeds import (
    DEFAULT_OUTPUT,
    FAR_BINS,
    FAR_TGT_X_MIN,
    build_hard_subset,
    excluded_seeds,
    signature_mm,
    verify_hard_subset,
)
from experiments.closed_loop_rl.reward import (
    build_preference_pairs,
    evaluate_episode,
    score_trajectory,
)
from experiments.transfer_events.common import read


def _tilt_quat(deg):
    """Quaternion (w, x, y, z) tilting local +z by `deg` degrees about x-axis."""
    rad = math.radians(deg)
    return [math.cos(rad / 2.0), math.sin(rad / 2.0), 0.0, 0.0]


def _make_frame(
    *,
    tick,
    act,
    tilt_deg=0.0,
    lift_mm=0.0,
    dx_mm=0.0,
    dy_mm=0.0,
    dz_mm=0.0,
    left_drive=1.0,
    right_drive=1.0,
    bilateral=(False, False),
    support=True,
    left_contact=False,
    right_contact=False,
    native_success=False,
    tgt=(0.20, 0.17, 0.846),
):
    contacts = []
    if left_contact:
        contacts.append(dict(ids=[1, 2], role=["left", "finger"], impulse=0.1))
    if right_contact:
        contacts.append(dict(ids=[1, 3], role=["right", "finger"], impulse=0.1))
    fp = [tgt[0] + dx_mm / 1000.0, tgt[1] + dy_mm / 1000.0, tgt[2] + dz_mm / 1000.0]
    drive = [0.0] * 14
    drive[6] = left_drive
    drive[13] = right_drive
    return dict(
        tick=tick,
        sim_s=tick * 0.05,
        action_index=act,
        query_index=act // 15,
        block_pose=[fp[0], fp[1], fp[2], *_tilt_quat(tilt_deg)],
        lift_mm=lift_mm,
        drive=drive,
        bilateral=list(bilateral),
        contacts=contacts,
        support_contact=support,
        native_success=native_success,
        box_functional_point=fp,
        target_functional_point=list(tgt),
    )


def _synth_episode(mode, *, seed=2026122401, tgt_x=0.205):
    """Build synthetic (frames, complete, setup) fixtures covering all outcome tiers."""
    dt = 0.05  # 4 ticks == 0.20s bilateral duration
    tgt = (tgt_x, 0.17, 0.846)
    setup = dict(
        dt=dt,
        initial_block_pose=[-0.18, 0.08, 0.842, 1.0, 0.0, 0.0, 0.0],
        initial_target_pose=[tgt[0], tgt[1], 0.846, 1.0, 0.0, 0.0, 0.0],
    )
    frames = []
    t = 0

    def add(n, **kw):
        nonlocal t
        for _ in range(n):
            frames.append(_make_frame(tick=t, act=t, tgt=tgt, **kw))
            t += 1

    if mode == "grasp_failure":
        add(10, lift_mm=0.0, dx_mm=-200.0, dy_mm=-80.0, dz_mm=0.0, left_drive=1.0, right_drive=1.0, support=True)
        complete = dict(seed=seed, actions=600, grasped=False, transferred_to_right=False, native_success=False)
        return frames, complete, setup

    # Stage 1: clean left grasp (6 ticks >= 0.2s, lift=150mm, no support)
    add(
        6,
        tilt_deg=1.5,
        lift_mm=150.0,
        dx_mm=-200.0,
        dy_mm=-150.0,
        dz_mm=150.0,
        left_drive=0.0,
        right_drive=1.0,
        bilateral=(True, False),
        support=False,
        left_contact=True,
    )

    if mode == "transfer_failure":
        add(
            6,
            tilt_deg=2.0,
            lift_mm=210.0,
            dx_mm=-200.0,
            dy_mm=-150.0,
            dz_mm=210.0,
            left_drive=0.0,
            right_drive=1.0,
            bilateral=(True, False),
            support=False,
            left_contact=True,
        )
        complete = dict(seed=seed, actions=600, grasped=True, transferred_to_right=False, native_success=False)
        return frames, complete, setup

    if mode == "pre_approach_collision":
        # Open right gripper bumps block to 85 deg before right gripper closes (like seed 4).
        add(
            3,
            tilt_deg=45.0,
            lift_mm=150.0,
            dx_mm=-200.0,
            dy_mm=-120.0,
            dz_mm=150.0,
            left_drive=0.0,
            right_drive=0.99,
            bilateral=(True, False),
            support=False,
            left_contact=True,
            right_contact=True,
        )
        add(
            3,
            tilt_deg=85.0,
            lift_mm=150.0,
            dx_mm=-200.0,
            dy_mm=-120.0,
            dz_mm=150.0,
            left_drive=0.0,
            right_drive=0.95,
            bilateral=(True, False),
            support=False,
            left_contact=True,
            right_contact=True,
        )
        # Right closes on tipped block and carries it sideways without touching table.
        add(
            6,
            tilt_deg=80.0,
            lift_mm=145.0,
            dx_mm=-105.0,
            dy_mm=58.0,
            dz_mm=140.0,
            left_drive=1.0,
            right_drive=0.0,
            bilateral=(False, True),
            support=False,
            right_contact=True,
        )
        add(
            3,
            tilt_deg=88.0,
            lift_mm=140.0,
            dx_mm=-100.0,
            dy_mm=60.0,
            dz_mm=140.0,
            left_drive=1.0,
            right_drive=0.99,
            bilateral=(False, True),
            support=False,
            right_contact=True,
        )
        complete = dict(seed=seed, actions=600, grasped=True, transferred_to_right=True, native_success=False)
        return frames, complete, setup

    # Stage 2 & 3: clean upright handover
    add(
        3,
        tilt_deg=2.2,
        lift_mm=160.0,
        dx_mm=-200.0,
        dy_mm=-160.0,
        dz_mm=155.0,
        left_drive=0.0,
        right_drive=0.0,
        bilateral=(True, True),
        support=False,
        left_contact=True,
        right_contact=True,
    )
    add(
        6,
        tilt_deg=2.5,
        lift_mm=160.0,
        dx_mm=-180.0,
        dy_mm=-140.0,
        dz_mm=155.0,
        left_drive=1.0,
        right_drive=0.0,
        bilateral=(False, True),
        support=False,
        right_contact=True,
    )

    if mode == "far_x_undershoot":
        add(
            4,
            tilt_deg=0.2,
            lift_mm=6.0,
            dx_mm=-36.0,
            dy_mm=12.0,
            dz_mm=0.0,
            left_drive=1.0,
            right_drive=0.99,
            bilateral=(False, False),
            support=True,
            native_success=False,
        )
        complete = dict(seed=seed, actions=600, grasped=True, transferred_to_right=True, native_success=False)
        return frames, complete, setup

    if mode == "borderline_success":
        add(
            4,
            tilt_deg=0.2,
            lift_mm=6.0,
            dx_mm=-22.0,
            dy_mm=10.0,
            dz_mm=0.0,
            left_drive=1.0,
            right_drive=0.85,
            bilateral=(False, False),
            support=True,
            native_success=True,
        )
        complete = dict(seed=seed, actions=285, grasped=True, transferred_to_right=True, native_success=True)
        return frames, complete, setup

    if mode == "clean_success":
        add(
            4,
            tilt_deg=0.1,
            lift_mm=6.0,
            dx_mm=-4.0,
            dy_mm=5.0,
            dz_mm=0.2,
            left_drive=1.0,
            right_drive=0.85,
            bilateral=(False, False),
            support=True,
            native_success=True,
        )
        complete = dict(seed=seed, actions=275, grasped=True, transferred_to_right=True, native_success=True)
        return frames, complete, setup

    raise ValueError(mode)


def test_hard_subset_manifest_integrity_and_zero_overlap():
    assert DEFAULT_OUTPUT.is_file()
    assert verify_hard_subset(DEFAULT_OUTPUT) is True
    data = read(DEFAULT_OUTPUT)

    # Exact reproducibility
    assert build_hard_subset() == data

    # Split and strata sizes
    train = data["splits"]["RL_TRAIN"]
    val = data["splits"]["RL_VAL"]
    far = data["strata"]["far_placement"]
    edge = data["strata"]["edge_pose"]
    assert len(train) == 20 and len(val) == 20
    assert len(far) == 20 and len(edge) == 20
    assert not set(train).intersection(val)
    assert not set(far).intersection(edge)
    assert set(train) | set(val) == set(far) | set(edge)

    # Zero overlap with H, L, D1, D2, and collection-manifest (both seed IDs and 1mm geometry)
    excl = excluded_seeds()
    selected = set(train) | set(val)
    for pool_name in ("L", "H", "D1", "D2", "collection", "all"):
        assert not selected.intersection(excl[pool_name]), f"overlap with {pool_name}"
    excl_sigs = {tuple(signature_mm(s)) for s in excl["all"]}
    sel_sigs = {tuple(r["signature_mm"]) for r in data["records"]}
    assert len(sel_sigs) == 40
    assert not sel_sigs.intersection(excl_sigs)

    # Far placement covers all 4 bins with tgt_x >= 0.190
    far_recs = [r for r in data["records"] if r["stratum"] == "far_placement"]
    assert all(r["tgt_x"] >= FAR_TGT_X_MIN for r in far_recs)
    bin_counts = {name: sum(r["far_bin"] == name for r in far_recs) for name, _, _ in FAR_BINS}
    assert all(v == 5 for v in bin_counts.values())

    # Edge pose has high boundary extremity
    edge_recs = [r for r in data["records"] if r["stratum"] == "edge_pose"]
    assert all(r["edge_score"] >= 0.80 for r in edge_recs)


def test_reward_monotonic_ordering_and_attribution():
    modes = [
        "clean_success",
        "borderline_success",
        "far_x_undershoot",
        "transfer_failure",
        "pre_approach_collision",
        "grasp_failure",
    ]
    scored = {}
    for m in modes:
        frames, complete, setup = _synth_episode(m)
        scored[m] = score_trajectory(frames, complete, setup, rollout_id=m)

    # Exact outcome classification
    for m in modes:
        assert scored[m]["outcome_class"] == m

    # Specific diagnostic flags
    assert scored["clean_success"]["native_success"] is True
    assert scored["clean_success"]["marginal_x_undershoot"] is False
    assert scored["clean_success"]["pre_approach_collision"] is False

    assert scored["borderline_success"]["native_success"] is True
    assert scored["borderline_success"]["marginal_x_undershoot"] is True
    assert scored["borderline_success"]["dx_mm"] == pytest.approx(-22.0)

    assert scored["far_x_undershoot"]["far_x_undershoot"] is True
    assert scored["far_x_undershoot"]["pre_approach_collision"] is False
    assert scored["far_x_undershoot"]["dx_mm"] == pytest.approx(-36.0)
    assert scored["far_x_undershoot"]["x_undershoot_mm"] == pytest.approx(36.0)

    assert scored["pre_approach_collision"]["pre_approach_collision"] is True
    assert scored["pre_approach_collision"]["pre_approach_right_contact"] is True
    assert scored["pre_approach_collision"]["pre_approach_collision_action"] == 6
    assert scored["pre_approach_collision"]["max_tilt_before_right_close_deg"] >= 80.0

    # Strict monotonic ordering across all 6 tiers
    rewards = [scored[m]["total_reward"] for m in modes]
    for hi, lo, m_hi, m_lo in zip(rewards, rewards[1:], modes, modes[1:]):
        assert hi > lo, f"expected {m_hi} ({hi}) > {m_lo} ({lo})"


def test_evaluate_episode_disk_layout(tmp_path: Path):
    frames, complete, setup = _synth_episode("far_x_undershoot", seed=42)
    ep_dir = tmp_path / "run_01" / "native" / "seed-42"
    ep_dir.mkdir(parents=True)
    (ep_dir / "complete.json").write_text(json.dumps(complete))
    (ep_dir / "setup.json").write_text(json.dumps(setup))
    (ep_dir / "physics.jsonl").write_text("\n".join(json.dumps(f) for f in frames) + "\n")

    direct = evaluate_episode(ep_dir, rollout_id="r0")
    via_parent = evaluate_episode(tmp_path / "run_01", rollout_id="r0")
    assert direct == via_parent
    assert direct["outcome_class"] == "far_x_undershoot"
    assert direct["far_x_undershoot"] is True
    assert direct["episode_path"] == str(ep_dir)


def test_build_preference_pairs_same_seed_and_margins():
    s1_clean = score_trajectory(*_synth_episode("clean_success", seed=101), rollout_id="s101-clean")
    s1_border = score_trajectory(*_synth_episode("borderline_success", seed=101), rollout_id="s101-border")
    s1_undershoot = score_trajectory(*_synth_episode("far_x_undershoot", seed=101), rollout_id="s101-under")
    s1_collision = score_trajectory(*_synth_episode("pre_approach_collision", seed=101), rollout_id="s101-col")
    s2_clean = score_trajectory(*_synth_episode("clean_success", seed=202), rollout_id="s202-clean")

    pairs = build_preference_pairs(
        [s1_clean, s1_border, s1_undershoot, s1_collision, s2_clean],
        min_margin=0.4,
        require_same_seed=True,
    )
    # Seed 202 has only 1 rollout -> no cross-seed pairs allowed.
    assert all(p["seed"] == 101 for p in pairs)
    pair_keys = {(p["chosen"]["rollout_id"], p["rejected"]["rollout_id"]): p for p in pairs}

    assert ("s101-clean", "s101-col") in pair_keys
    assert pair_keys[("s101-clean", "s101-col")]["pair_type"] == "success_over_pre_approach_collision"
    assert ("s101-clean", "s101-under") in pair_keys
    assert pair_keys[("s101-clean", "s101-under")]["pair_type"] == "success_over_far_x_undershoot"
    assert ("s101-under", "s101-col") in pair_keys
    assert pair_keys[("s101-under", "s101-col")]["pair_type"] == "far_x_undershoot_over_pre_approach_collision"

    # Strict margin & ordering check
    margins = [p["reward_margin"] for p in pairs]
    assert margins == sorted(margins, reverse=True)
    assert all(m >= 0.4 for m in margins)
    # Invariant: no failed rollout can beat an official success
    for p in pairs:
        assert not (p["rejected"]["native_success"] and not p["chosen"]["native_success"])

    # Respects max_pairs_per_seed
    capped = build_preference_pairs(
        [s1_clean, s1_border, s1_undershoot, s1_collision],
        min_margin=0.4,
        max_pairs_per_seed=2,
    )
    assert len(capped) == 2
    assert capped[0]["reward_margin"] >= capped[1]["reward_margin"]

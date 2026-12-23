"""Physics-grounded episode attribution, staged scalar reward, and preference pair builder."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from experiments.transfer_events.common import read, require

SUCCESS_XY_TOL_MM = 30.0
SUCCESS_Z_TOL_MM = 10.0
SUCCESS_RIGHT_OPEN = 0.80
BORDERLINE_XY_MM = 15.0
BORDERLINE_Z_MM = 5.0
FAR_TGT_X_M = 0.190

PRE_APPROACH_TILT_DEG = 20.0
PRE_APPROACH_TILT_JUMP_DEG = 15.0
RIGHT_CLOSE_START_DRIVE = 0.80
RIGHT_CLOSED_DRIVE = 0.05

# Staged reward weights (strictly monotonic across behavioral quality tiers).
W_GRASP = 1.0
W_APPROACH = 1.0
PRE_APPROACH_COLLISION_PENALTY = 0.5
W_TRANSFER = 1.5
W_PLACEMENT = 2.5
W_X_UNDERSHOOT_PENALTY = 0.25
W_SUCCESS = 4.0
W_EFFICIENCY = 0.5


def quat_tilt_deg(q):
    """Angle in degrees between block local z-axis and world +z axis (w, x, y, z)."""
    _, x, y, _ = map(float, q)
    cos_theta = max(-1.0, min(1.0, abs(1.0 - 2.0 * (x * x + y * y))))
    return math.degrees(math.acos(cos_theta))


def _resolve_episode_dir(path):
    p = Path(path)
    if (p / "physics.jsonl").is_file() and (p / "complete.json").is_file() and (p / "setup.json").is_file():
        return p
    nested = sorted((p / "native").glob("seed-*")) if (p / "native").is_dir() else []
    if len(nested) == 1 and (nested[0] / "physics.jsonl").is_file():
        return nested[0]
    raise FileNotFoundError(f"Episode artifacts (physics.jsonl/complete.json/setup.json) not found in {p}")


def _classify_outcome(
    *,
    native_success,
    grasped,
    transferred_to_right,
    pre_approach_collision,
    dx_mm,
    dy_mm,
    dz_mm,
):
    if native_success:
        if (
            not pre_approach_collision
            and abs(dx_mm) <= BORDERLINE_XY_MM
            and abs(dy_mm) <= BORDERLINE_XY_MM
            and abs(dz_mm) <= BORDERLINE_Z_MM
        ):
            return "clean_success"
        return "borderline_success"
    if not grasped:
        return "grasp_failure"
    if pre_approach_collision:
        return "pre_approach_collision"
    if not transferred_to_right:
        return "transfer_failure"
    if dx_mm <= -SUCCESS_XY_TOL_MM and abs(dy_mm) < SUCCESS_XY_TOL_MM and abs(dz_mm) < SUCCESS_Z_TOL_MM:
        return "far_x_undershoot"
    return "placement_error"


def score_trajectory(frames, complete, setup, *, rollout_id=None, episode_path=None):
    """Compute physical attribution metrics and continuous staged reward from parsed records."""
    require(len(frames) > 0, "empty physics trajectory")
    dt = float(setup["dt"])
    require(math.isfinite(dt) and dt > 0, "bad dt")

    init_target = setup["initial_target_pose"]
    tgt_x_m = float(init_target[0])
    tgt_y_m = float(init_target[1])

    both = [0, 0]
    solo = 0
    left_held = False
    phys_grasped = False
    phys_transferred = False

    left_grasp_action = None
    baseline_grasp_tilt_deg = None
    right_close_start_action = None
    right_closed_action = None
    right_bilat_action = None
    left_release_action = None
    transfer_confirmed_action = None
    transfer_tilt_deg = None

    max_tilt_before_right_close_deg = 0.0
    pre_approach_right_contact = False
    pre_approach_collision_action = None

    min_post_transfer_xy_mm = None
    release_err = None
    final_metrics = None

    for fr in frames:
        act = fr.get("action_index")
        bp = fr["block_pose"]
        fp = fr["box_functional_point"]
        tp = fr["target_functional_point"]
        dx_mm = (float(fp[0]) - float(tp[0])) * 1000.0
        dy_mm = (float(fp[1]) - float(tp[1])) * 1000.0
        dz_mm = (float(fp[2]) - float(tp[2])) * 1000.0
        xy_mm = math.hypot(dx_mm, dy_mm)
        tilt_deg = quat_tilt_deg(bp[3:7])
        drive = fr["drive"]
        right_drive = float(drive[13])
        bilat = fr["bilateral"]
        support = bool(fr["support_contact"])
        lift_mm = float(fr["lift_mm"])
        contacts = fr.get("contacts", [])
        left_contact = any(c.get("role") and c["role"][0] == "left" for c in contacts)
        right_contact = any(c.get("role") and c["role"][0] == "right" for c in contacts)

        for si in (0, 1):
            both[si] = both[si] + 1 if bilat[si] else 0
            if both[si] * dt >= 0.2 and not support and lift_mm >= 30.0:
                phys_grasped = True
                if si == 0 and not left_held:
                    left_held = True
                    left_grasp_action = act
                    baseline_grasp_tilt_deg = tilt_deg

        if left_held:
            if right_close_start_action is None and right_drive < RIGHT_CLOSE_START_DRIVE:
                right_close_start_action = act
            if right_closed_action is None and right_drive <= RIGHT_CLOSED_DRIVE:
                right_closed_action = act

            # Track tilt instability between established left grasp and completed right closure.
            if right_closed_action is None:
                if tilt_deg > max_tilt_before_right_close_deg:
                    max_tilt_before_right_close_deg = tilt_deg
                if right_contact:
                    pre_approach_right_contact = True
                if (
                    pre_approach_collision_action is None
                    and baseline_grasp_tilt_deg is not None
                    and tilt_deg >= PRE_APPROACH_TILT_DEG
                    and (tilt_deg - baseline_grasp_tilt_deg) >= PRE_APPROACH_TILT_JUMP_DEG
                ):
                    pre_approach_collision_action = act

            if bilat[1] and right_bilat_action is None:
                right_bilat_action = act
            if right_bilat_action is not None and not left_contact and left_release_action is None:
                left_release_action = act

        solo = solo + 1 if left_held and bilat[1] and not left_contact and not support else 0
        if solo * dt >= 0.2 and not phys_transferred:
            phys_transferred = True
            transfer_confirmed_action = act
            transfer_tilt_deg = tilt_deg

        if phys_transferred:
            if min_post_transfer_xy_mm is None or xy_mm < min_post_transfer_xy_mm:
                min_post_transfer_xy_mm = xy_mm
            if release_err is None and right_drive > SUCCESS_RIGHT_OPEN:
                release_err = (dx_mm, dy_mm, dz_mm)

        final_metrics = dict(
            act=act,
            dx_mm=dx_mm,
            dy_mm=dy_mm,
            dz_mm=dz_mm,
            xy_mm=xy_mm,
            tilt_deg=tilt_deg,
            right_drive=right_drive,
            support_contact=support,
            native_success=bool(fr["native_success"]),
        )

    grasped = bool(complete.get("grasped", phys_grasped))
    transferred = bool(complete.get("transferred_to_right", phys_transferred))
    native_success = bool(complete.get("native_success", final_metrics["native_success"]))
    actions = int(complete.get("actions", (final_metrics["act"] or 0) + 1))
    seed = int(complete["seed"])

    baseline_tilt = 0.0 if baseline_grasp_tilt_deg is None else baseline_grasp_tilt_deg
    tilt_jump = max(0.0, max_tilt_before_right_close_deg - baseline_tilt) if left_held else 0.0
    pre_approach_collision = bool(
        left_held
        and max_tilt_before_right_close_deg >= PRE_APPROACH_TILT_DEG
        and tilt_jump >= PRE_APPROACH_TILT_JUMP_DEG
    )

    dx_mm = final_metrics["dx_mm"]
    dy_mm = final_metrics["dy_mm"]
    dz_mm = final_metrics["dz_mm"]
    xy_mm = final_metrics["xy_mm"]
    final_tilt_deg = final_metrics["tilt_deg"]
    x_undershoot_mm = max(0.0, -dx_mm)

    far_x_target = bool(tgt_x_m >= FAR_TGT_X_M)
    far_x_undershoot = bool(
        not native_success
        and transferred
        and not pre_approach_collision
        and dx_mm <= -SUCCESS_XY_TOL_MM
        and abs(dy_mm) < SUCCESS_XY_TOL_MM
        and abs(dz_mm) < SUCCESS_Z_TOL_MM
    )
    marginal_x_undershoot = bool(native_success and dx_mm <= -BORDERLINE_XY_MM)

    outcome_class = _classify_outcome(
        native_success=native_success,
        grasped=grasped,
        transferred_to_right=transferred,
        pre_approach_collision=pre_approach_collision,
        dx_mm=dx_mm,
        dy_mm=dy_mm,
        dz_mm=dz_mm,
    )

    # Staged scalar reward components.
    r_grasp = W_GRASP if grasped else 0.0
    if grasped:
        excess_approach_tilt = max(0.0, max_tilt_before_right_close_deg - 5.0)
        r_approach = W_APPROACH * max(0.0, 1.0 - excess_approach_tilt / 30.0)
        if pre_approach_collision:
            r_approach -= PRE_APPROACH_COLLISION_PENALTY
    else:
        r_approach = 0.0

    if transferred:
        eff_xfer_tilt = final_tilt_deg if transfer_tilt_deg is None else transfer_tilt_deg
        r_transfer = W_TRANSFER * max(0.0, 1.0 - max(0.0, eff_xfer_tilt - 5.0) / 45.0)
        xy_score = math.exp(-xy_mm / SUCCESS_XY_TOL_MM)
        z_score = math.exp(-abs(dz_mm) / SUCCESS_Z_TOL_MM)
        upright_score = max(0.0, 1.0 - final_tilt_deg / 30.0)
        r_placement = W_PLACEMENT * (0.55 * xy_score + 0.25 * z_score + 0.20 * upright_score)
        r_x_penalty = -W_X_UNDERSHOOT_PENALTY * min(
            1.0, max(0.0, x_undershoot_mm - BORDERLINE_XY_MM) / SUCCESS_XY_TOL_MM
        )
    else:
        r_transfer = 0.0
        r_placement = 0.0
        r_x_penalty = 0.0

    r_success = W_SUCCESS if native_success else 0.0
    r_efficiency = W_EFFICIENCY * max(0.0, 1.0 - actions / 600.0) if native_success else 0.0
    total_reward = r_grasp + r_approach + r_transfer + r_placement + r_x_penalty + r_success + r_efficiency

    return dict(
        seed=seed,
        rollout_id=rollout_id if rollout_id is not None else f"seed-{seed}",
        episode_path=str(episode_path) if episode_path is not None else None,
        native_success=native_success,
        grasped=grasped,
        transferred_to_right=transferred,
        actions=actions,
        outcome_class=outcome_class,
        tgt_x_m=round(tgt_x_m, 6),
        tgt_y_m=round(tgt_y_m, 6),
        far_x_target=far_x_target,
        pre_approach_collision=pre_approach_collision,
        pre_approach_right_contact=pre_approach_right_contact,
        pre_approach_collision_action=pre_approach_collision_action,
        baseline_grasp_tilt_deg=round(baseline_tilt, 3),
        max_tilt_before_right_close_deg=round(max_tilt_before_right_close_deg, 3),
        pre_approach_tilt_jump_deg=round(tilt_jump, 3),
        transfer_tilt_deg=None if transfer_tilt_deg is None else round(transfer_tilt_deg, 3),
        dx_mm=round(dx_mm, 3),
        dy_mm=round(dy_mm, 3),
        dz_mm=round(dz_mm, 3),
        xy_mm=round(xy_mm, 3),
        x_undershoot_mm=round(x_undershoot_mm, 3),
        far_x_undershoot=far_x_undershoot,
        marginal_x_undershoot=marginal_x_undershoot,
        final_tilt_deg=round(final_tilt_deg, 3),
        final_right_drive=round(final_metrics["right_drive"], 4),
        final_support_contact=final_metrics["support_contact"],
        min_post_transfer_xy_mm=(
            None if min_post_transfer_xy_mm is None else round(min_post_transfer_xy_mm, 3)
        ),
        release_dx_mm=None if release_err is None else round(release_err[0], 3),
        release_dy_mm=None if release_err is None else round(release_err[1], 3),
        release_dz_mm=None if release_err is None else round(release_err[2], 3),
        milestones=dict(
            left_grasp_action=left_grasp_action,
            right_close_start_action=right_close_start_action,
            right_closed_action=right_closed_action,
            right_bilat_action=right_bilat_action,
            left_release_action=left_release_action,
            transfer_confirmed_action=transfer_confirmed_action,
        ),
        components=dict(
            r_grasp=round(r_grasp, 4),
            r_approach=round(r_approach, 4),
            r_transfer=round(r_transfer, 4),
            r_placement=round(r_placement, 4),
            r_x_undershoot_penalty=round(r_x_penalty, 4),
            r_success=round(r_success, 4),
            r_efficiency=round(r_efficiency, 4),
        ),
        total_reward=round(total_reward, 4),
    )


def evaluate_episode(path, *, rollout_id=None):
    """Load physics.jsonl, complete.json, and setup.json from an episode directory and score it."""
    ep_dir = _resolve_episode_dir(path)
    complete = read(ep_dir / "complete.json")
    setup = read(ep_dir / "setup.json")
    with (ep_dir / "physics.jsonl").open() as f:
        frames = [json.loads(line) for line in f if line.strip()]
    return score_trajectory(frames, complete, setup, rollout_id=rollout_id, episode_path=ep_dir)


def _pair_type(chosen, rejected):
    c_ok = bool(chosen["native_success"])
    r_ok = bool(rejected["native_success"])
    r_cls = rejected.get("outcome_class", "unknown")
    if c_ok and not r_ok:
        return f"success_over_{r_cls}"
    if c_ok and r_ok:
        return "precision_over_borderline_success"
    return f"{chosen.get('outcome_class', 'failure')}_over_{r_cls}"


def _pair_summary(rec):
    return dict(
        rollout_id=rec.get("rollout_id"),
        episode_path=rec.get("episode_path"),
        total_reward=float(rec["total_reward"]),
        native_success=bool(rec["native_success"]),
        outcome_class=rec.get("outcome_class"),
        dx_mm=rec.get("dx_mm"),
        dy_mm=rec.get("dy_mm"),
        dz_mm=rec.get("dz_mm"),
        pre_approach_collision=bool(rec.get("pre_approach_collision", False)),
    )


def build_preference_pairs(records, *, min_margin=0.5, require_same_seed=True, max_pairs_per_seed=None):
    """Build ordered (chosen, rejected) preference pairs for RFT / DPO-LoRA post-training."""
    require(min_margin > 0 and math.isfinite(min_margin), "min_margin must be positive")
    if max_pairs_per_seed is not None:
        require(type(max_pairs_per_seed) is int and max_pairs_per_seed > 0, "bad max_pairs_per_seed")

    groups = defaultdict(list)
    for idx, rec in enumerate(records):
        key = int(rec["seed"]) if require_same_seed else "_all"
        groups[key].append((idx, rec))

    pairs = []
    for key in sorted(groups, key=str):
        items = groups[key]
        group_pairs = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                _, a = items[i]
                _, b = items[j]
                ra, rb = float(a["total_reward"]), float(b["total_reward"])
                if abs(ra - rb) < min_margin:
                    continue
                chosen, rejected = (a, b) if ra > rb else (b, a)
                # Safety invariant: never prefer a failed rollout over an official success.
                if bool(rejected["native_success"]) and not bool(chosen["native_success"]):
                    continue
                margin = round(float(chosen["total_reward"]) - float(rejected["total_reward"]), 4)
                group_pairs.append(
                    dict(
                        seed=int(chosen["seed"]) if require_same_seed else None,
                        reward_margin=margin,
                        pair_type=_pair_type(chosen, rejected),
                        chosen=_pair_summary(chosen),
                        rejected=_pair_summary(rejected),
                    )
                )
        group_pairs.sort(
            key=lambda p: (
                -p["reward_margin"],
                str(p["chosen"]["rollout_id"]),
                str(p["rejected"]["rollout_id"]),
            )
        )
        if max_pairs_per_seed is not None:
            group_pairs = group_pairs[:max_pairs_per_seed]
        pairs.extend(group_pairs)

    pairs.sort(
        key=lambda p: (
            -p["reward_margin"],
            -1 if p["seed"] is None else p["seed"],
            str(p["chosen"]["rollout_id"]),
            str(p["rejected"]["rollout_id"]),
        )
    )
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Single episode dir or parent dir with seed-* episodes")
    args = parser.parse_args()
    p = args.path
    if (p / "physics.jsonl").is_file() or ((p / "native").is_dir() and list((p / "native").glob("seed-*"))):
        print(json.dumps(evaluate_episode(p), ensure_ascii=False, indent=2))
    else:
        eps = sorted(x.parent for x in p.rglob("physics.jsonl"))
        recs = [evaluate_episode(ep, rollout_id=ep.name) for ep in eps]
        print(json.dumps(recs, ensure_ascii=False, indent=2))

"""One-based predicted indices. The only control output is a prefix length."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .common import TIMINGS, require
from .observations import valid

ARMS = (slice(0, 6), slice(7, 13))
ARM_INDICES = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)
GRIPPER_INDICES = (6, 13)
METHODS = ("F15", "F8", *TIMINGS, "M", "PACE15")
DETECTORS = ("strict", "stable", "slow3")
# Wider tolerance is a sensitivity control, excluded from run and plan CLIs.
BENCHMARK_DETECTORS = (*DETECTORS, "wide")
DEFAULT_DETECTOR = "stable"
# A pair of samples with bounded ±0.0002 noise can differ by 0.0004.
# Applied to command differences. The 0.05 net travel requirement stays in force.
BANDS = {"stable": 0.0005, "slow3": 0.0005, "wide": 0.0025}
# Cross-block state continuity tolerances for non-strict detectors.
# Arms pass through mplib TOPP and PhysX float32 drive_target; grippers use
# linspace/clip without TOPP and sit near the 0.05 / 0.0005 decision thresholds.
CROSS_BLOCK_ARM_ATOL = 2e-3
CROSS_BLOCK_GRIPPER_ATOL = 1e-4


@dataclass(frozen=True)
class Config:
    method: str = "F15"
    schedule: tuple | None = None
    threshold: float | None = None
    detector: str = DEFAULT_DETECTOR

    def __post_init__(self):
        require(self.method in METHODS, "unknown method")
        require(self.detector in DETECTORS, "unknown detector")
        if self.schedule is not None:
            q, k = self.schedule
            require(
                self.method == "M" and type(q) is type(k) is int and 0 <= q < 40 and 1 <= k < 15,
                "bad M schedule",
            )
        if self.method == "PACE15":
            require(
                self.threshold is not None and np.isfinite(self.threshold) and self.threshold > 0,
                "PACE15 needs calibrated threshold",
            )


class Decision(NamedTuple):
    k: int
    reason: str
    predicted_events: dict
    diagnostics: dict


def _release(left, c, limit, band):
    """Return first onset and any veto. Never search past a rejected candidate."""
    if not band:
        if np.any(np.diff(left[: c + 1]) > 1e-4):
            return None, "early_release"
        return next((i for i in range(c + 1, 51) if left[i] - left[i - 1] > 1e-4), None), None

    # Track excursions from the running minimum, not just adjacent deltas.
    # Otherwise a slow series of sub-band steps can conceal an early release.
    window = left[: limit + 1]
    rises = np.flatnonzero(window - np.minimum.accumulate(window) > band)
    if not len(rises):
        return None, "no_release_in_window"
    r = int(rises[0])
    if r <= c:
        return None, "early_release"
    if left[r] - left[r - 1] <= band:
        return r, "ambiguous_drift"
    return r, None


def detect(state, actions, history, limit, detector=DEFAULT_DETECTOR):
    band = 0.0 if detector == "strict" else BANDS[detector]
    return _detect(state, actions, history, limit, band=band, third=detector == "slow3")


def _state_matches(previous, current, *, tolerant):
    """Exact match for strict baseline; split arm/gripper bounds otherwise."""
    if not tolerant:
        return bool(np.array_equal(previous, current))
    diff = np.abs(np.asarray(previous, dtype=float) - np.asarray(current, dtype=float))
    return bool(
        np.all(diff[list(ARM_INDICES)] <= CROSS_BLOCK_ARM_ATOL)
        and np.all(diff[list(GRIPPER_INDICES)] <= CROSS_BLOCK_GRIPPER_ATOL)
    )


def _detect(state, actions, history, limit, *, band, third):
    left, right = np.vstack([state, actions])[:, [6, 13]].astype(float).T
    events = dict(c=None, r=None)
    info = dict(cross_block=False, positions={})

    def done(reason):
        return reason, events, info

    # A confirmed previous pair already has a fresh observation.
    if right[0] <= 0.05:
        if len(history.tail) != 2:
            return done("missing_history")
        if not _state_matches(history.tail[-1], state, tolerant=bool(band)):
            return done("state_mismatch")
        if history.tail[0][13] <= 0.05:
            return done("already_observed")
        if right[1] > 0.05:
            return done("right_bounce")
        c = 1
        info["cross_block"] = True
    else:
        c = next((i for i in range(2, 51) if right[i - 2] > 0.05 >= max(right[i - 1 : i + 1])), None)
        if c is None:
            return done("no_close")
    events["c"] = c
    if c >= limit:
        return done("close_outside_window")
    if band:
        before = history.tail[0][13] if c == 1 else right[c - 2]
        if before - min(right[c - 1], right[c]) <= band:
            return done("right_chatter")
    if np.any(left[c - 1 : c + 1] > 0.05):
        return done("early_release")
    r, veto = _release(left, c, limit, band)
    events["r"] = r
    if veto:
        return done(veto)
    if r is None:
        return done("no_release")
    if r > limit:
        return done("release_outside_window")
    if np.any(left[c - 1 : r] > 0.05):
        return done("left_not_closed")
    if np.any(right[c : r + 2] > 0.05):
        return done("right_reopened")
    if left[r + 1] <= left[r]:
        return done("spike")
    if band and left[r + 1] - left[r] <= band:
        return done("unconfirmed_rise")
    # Do not attribute the next large jump to a barely rising precursor.
    if band and left[r] - left[r - 1] < 0.1 * (left[r + 1] - left[r - 1]):
        return done("ambiguous_onset")
    if left[r + 1] - left[r - 1] <= 0.05:
        # Experimental ablation only. Keep the original onset and look no
        # further than K0+1, even if the candidate has more future rows.
        if not third or r + 2 > limit + 1:
            return done("weak_rise")
        if right[r + 2] > 0.05:
            return done("right_reopened")
        if min(np.diff(left[r - 1 : r + 3])) < 0.01 or left[r + 2] - left[r - 1] <= 0.05:
            return done("weak_rise")
        info["confirmation_rows"] = 3
    if any(right[i - 2] > 0.05 >= max(right[i - 1 : i + 1]) for i in range(c + 1, limit + 1)):
        return done("conflicting_events")
    opened = left[r : limit + 1]
    if np.any(np.diff(opened) < -0.05):
        return done("conflicting_events")
    if band:
        # A reversal can be spread over several sub-threshold steps.
        if np.any(np.maximum.accumulate(opened) - opened > 0.05):
            return done("release_reversed")
    info["positions"] = dict(Early=c, Mid=(c + r) // 2, Late=max(c, r - 4))
    return done("opportunity")


def select_prefix(state14, actions50x14, history, remaining, config):
    state = valid(state14, (14,))
    actions = valid(actions50x14, (50, 14))
    require(type(remaining) is int and 0 < remaining <= 600, "stop outside positive budget")
    limit = min(15, remaining)
    method = config.method
    if method == "PACE15":
        try:
            from pace.core import select_horizon
        except ImportError as exc:
            raise RuntimeError("PACE15 needs pinned pace/src and scipy") from exc
        horizon = select_horizon(actions, config.threshold, arms=ARMS, max_horizon=15)
        require(1 <= horizon <= 15, "invalid PACE length")
        return Decision(
            min(horizon, remaining), "pace", {}, dict(arms=["0:6", "7:13"], threshold=config.threshold)
        )
    if method == "M":
        if config.schedule and not history.used:
            q, k = config.schedule
            if q == history.query_index and k < limit:
                return Decision(k, "schedule", {}, {})
        return Decision(limit, "fixed", {}, {})
    if method == "F8":
        return Decision(min(8, limit), "fixed", {}, {})
    if history.used and method in TIMINGS:
        return Decision(limit, "used", {}, {})
    reason, events, info = detect(state, actions, history, limit, config.detector)
    if method == "F15":
        return Decision(limit, "fixed", events, dict(info, shadow=reason))
    if reason == "opportunity":
        return Decision(info["positions"][method], "event", events, info)
    return Decision(limit, reason, events, info)

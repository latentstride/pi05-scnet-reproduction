"""One-based predicted indices. The only control output is a prefix length."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .common import TIMINGS, require
from .observations import valid

ARMS = (slice(0, 6), slice(7, 13))
METHODS = ("F15", "F8", *TIMINGS, "M", "PACE15")


@dataclass(frozen=True)
class Config:
    method: str = "F15"
    schedule: tuple | None = None
    threshold: float | None = None

    def __post_init__(self):
        require(self.method in METHODS, "unknown method")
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


def detect(state, actions, history, limit):
    left, right = np.vstack([state, actions])[:, [6, 13]].astype(float).T
    events = dict(c=None, r=None)
    info = dict(cross_block=False, positions={})

    def done(reason):
        return reason, events, info

    # A confirmed previous pair already has a fresh observation.
    if right[0] <= 0.05:
        if len(history.tail) != 2:
            return done("missing_history")
        if not np.array_equal(history.tail[-1], state):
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
    if np.any(left[c - 1 : c + 1] > 0.05) or np.any(np.diff(left[: c + 1]) > 1e-4):
        return done("early_release")
    r = next((i for i in range(c + 1, 51) if left[i] - left[i - 1] > 1e-4), None)
    events["r"] = r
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
    if left[r + 1] - left[r - 1] <= 0.05:
        return done("weak_rise")
    if any(right[i - 2] > 0.05 >= max(right[i - 1 : i + 1]) for i in range(c + 1, limit + 1)) or np.any(
        np.diff(left[r : limit + 1]) < -0.05
    ):
        return done("conflicting_events")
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
    reason, events, info = detect(state, actions, history, limit)
    if method == "F15":
        return Decision(limit, "fixed", events, dict(info, shadow=reason))
    if reason == "opportunity":
        return Decision(info["positions"][method], "event", events, info)
    return Decision(limit, reason, events, info)

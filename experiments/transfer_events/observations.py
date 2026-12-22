"""Only command rows cross the selector boundary. No simulator state."""

from dataclasses import dataclass

import numpy as np

from .common import require


def valid(value, shape):
    x = np.asarray(value)
    require(
        x.shape == shape and x.dtype.kind in "iuf" and np.isfinite(x).all(),
        f"finite numeric {shape} required",
    )
    grips = x[..., [6, 13]]
    require(((grips >= 0) & (grips <= 1)).all(), "gripper outside [0,1]")
    return x


@dataclass(frozen=True)
class History:
    tail: tuple = ()
    query_index: int = 0
    used: bool = False


@dataclass(frozen=True)
class Observation:
    state14: tuple
    requested: int
    intervention: bool
    terminal: bool


def commit_execution(history, executed_rows, observations, actual_count):
    """Keep the last two confirmed targets, even after a one-row prefix."""
    require(
        type(actual_count) is int and 0 < actual_count <= observations.requested <= 15, "actual_count"
    )
    require(
        observations.terminal or actual_count == observations.requested, "unexpected short execution"
    )
    state = valid(observations.state14, (14,))
    rows = valid(executed_rows, (actual_count, 14))
    used = (
        observations.intervention
        and not observations.terminal
        and actual_count == observations.requested
    )
    tail = tuple(map(tuple, np.vstack([state, rows])[-2:]))
    return History(tail, history.query_index + 1, history.used or used)

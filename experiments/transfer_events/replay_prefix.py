"""Synthetic A/B/C/D interface only. A new isolated sink replays each prefix."""

from copy import deepcopy

import numpy as np

from .common import digest, require
from .observations import valid
from .run_episode import fingerprint


def replay(prefix, old_h50, cut, old_images, next_query, reset, query, shadow, *, atol=0.0):
    prefix = valid(prefix, (len(prefix), 14))
    old = valid(old_h50, (50, 14))
    require(
        0 < cut < 15 and cut <= len(prefix) < 600 and np.array_equal(prefix[-cut:], old[:cut]),
        "prefix mismatch",
    )
    n = min(15 - cut, 600 - len(prefix))
    result = {}
    for branch in "ABCD":
        sink = reset()
        for row in prefix:
            sink.step(row.copy())
        # Alignment diagnostics are never passed to query.
        state, images, telemetry = sink.snapshot()
        state = valid(state, (14,)).copy()
        rgb = {k: fingerprint(v) for k, v in images.items()}
        if branch == "A":
            baseline = deepcopy((state, rgb, telemetry))
        ref, pictures, physical = baseline
        aligned = (
            np.allclose(state, ref, atol=atol, rtol=0)
            and rgb == pictures
            and set(physical) == set(telemetry)
            and all(np.allclose(physical[k], telemetry[k], atol=atol, rtol=0) for k in physical)
        )
        if not aligned:
            result[branch] = dict(
                aligned=False, exclusion_reason="prefix state, physics or RGB mismatch"
            )
            continue
        selected = old_images if branch == "D" else images
        tail = old[cut : cut + n]
        sampled = None
        if branch != "A":
            call = shadow if branch == "C" else query
            sampled = valid(call(next_query, state.copy(), deepcopy(selected)), (50, 14))
            if branch != "C":
                tail = sampled[:n]
        for row in tail:
            sink.step(row.copy())
        result[branch] = dict(
            aligned=True,
            prefix_digest=fingerprint(prefix),
            tail_digest=fingerprint(tail),
            rgb_digest=digest({k: fingerprint(v) for k, v in selected.items()}),
            state_digest=fingerprint(state),
            next_index=next_query + int(branch in "BD"),
            noise_spec=digest([42, next_query, 10]) if sampled is not None else None,
            output_digest=fingerprint(sampled) if sampled is not None else None,
            rows=n,
            end_state=fingerprint(sink.snapshot()[0]),
        )
    return result

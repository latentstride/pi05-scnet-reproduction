"""Pure plan construction. No launch command or runtime credentials."""

import csv
import random
import re

import numpy as np

from .common import (
    COLLECTION_HASH,
    FINAL,
    H_HASH,
    IDENTITY,
    ROOT,
    TIMINGS,
    checked,
    deployment_files,
    digest,
    protocol_detector,
    read,
    require,
    sha,
)
from .policies import DEFAULT_DETECTOR, DETECTORS, Config

SEEDS = {
    "L": [0, 3, 5, 1, 2, 4, 6, 7, 8, 9],
    "D1": list(range(2026122300, 2026122310)),
    "D2": list(range(2026122310, 2026122330)),
    "H": list(range(2026122200, 2026122300)),
}


def preview(seed):
    # Clean draw order in check_public.py and pinned handover_block.py.
    g = np.random.RandomState(seed)
    g.uniform(0, 0)
    g.randn(3)
    g.uniform(0, 0)
    x, y = g.uniform(-0.25, -0.05), g.uniform(0, 0.25)
    g.uniform(0.842, 0.842)
    g.uniform(0, 0)
    g.uniform(0, 0)
    return x, y, g.uniform(-0.2, 0.2), g.uniform(0.1, 0.25), g.uniform(0.15, 0.2)


def verify_sets(path):
    with checked(path, H_HASH).open(newline="") as f:
        rows = list(csv.DictReader(f))
    require(
        [int(r["scene_seed"]) for r in rows] == SEEDS["H"]
        and all(r["status"] == "NOT_RUN" for r in rows),
        "holdout order or status",
    )
    m = read(checked(FINAL / "collection-manifest.json", COLLECTION_HASH))
    excluded = (
        set(m["blocked_original_seeds"])
        | set(SEEDS["L"])
        | set(range(1000, 1155))
        | {r["seed"] for r in m["accepted"]}
    )
    reserved = SEEDS["H"] + SEEDS["D1"] + SEEDS["D2"]
    require(
        len(excluded) == 206 and len(set(reserved)) == 130 and not excluded.intersection(reserved),
        "overlap",
    )

    def signature(s):
        x, y, _, u, v = preview(s)
        return tuple(round(1000 * w) for w in (x, y, u, v))

    for s, row in zip(SEEDS["H"], rows):
        require(
            all(round(x, 8) == float(y) for x, y in zip(preview(s), list(row.values())[2:7])),
            "preview drift",
        )
    xy = set(map(signature, reserved))
    require(len(xy) == 130 and not xy.intersection(map(signature, excluded)), "preview overlap")
    return dict(unique_xy_mm=len(xy), excluded=len(excluded), numpy=np.__version__, initialized=False)


def schedule(d1, random_seed=7283):
    """Draw once by ordinal, independently of geometry, noise and grippers."""
    require(len(d1) == 10, "need ten D1 entries including nulls")
    for item in d1:
        Config("M", item)
    rng = random.Random(random_seed)
    return [rng.choice(d1) for _ in SEEDS["D2"]]


def freeze_inputs(split, detector=DEFAULT_DETECTOR):
    require(detector in DETECTORS, "unknown detector")
    directory = ROOT / "experiments/transfer_events"
    files = deployment_files()
    result = dict(
        detector=detector,
        seed_list_sha256=digest(SEEDS[split]),
        holdout_sha256=H_HASH,
        patch_sha256=digest(files),
        policy_sha256=sha(directory / "policies.py"),
        analysis_sha256=sha(directory / "summarize_pairs.py"),
    )
    if split == "D2":
        path = directory / "configs/pace15.json"
        result.update(calibration_sha256=sha(path), pace_threshold=read(path)["threshold"])
    return result


def validate_freeze(split, frozen, detector):
    require(
        frozen.get("split") == split
        and frozen.get("candidate") in TIMINGS
        and frozen.get("frozen") is True,
        "explicit frozen candidate required",
    )
    require(re.fullmatch("[a-f0-9]{40}", frozen["git_sha"]), "git_sha")
    for key in ("patch_sha256", "environment_sha256", "analysis_sha256", "policy_sha256"):
        require(re.fullmatch("[a-f0-9]{64}", frozen[key]), key)
    for field, expected in freeze_inputs(split, detector).items():
        require(frozen.get(field) == expected, "frozen input mismatch " + field)
    if split == "H":
        require(frozen["holdout_sha256"] == H_HASH, "H hash")
    if split == "D2":
        require(frozen["schedule"] == schedule(frozen["d1_interventions"]), "M schedule mismatch")
        Config("PACE15", threshold=frozen["pace_threshold"], detector=detector)
        require(re.fullmatch("[a-f0-9]{64}", frozen["calibration_sha256"]), "calibration")


def build(split, freeze=None, *, detector=DEFAULT_DETECTOR):
    require(detector in DETECTORS, "unknown detector")
    if split in ("D2", "H") or freeze is not None:
        validate_freeze(split, freeze or {}, detector)
    candidate = (freeze or {}).get("candidate")
    methods = {
        "L": ["F15"],
        "D1": ["F15", "F8", *TIMINGS],
        "D2": ["F15", "PACE15", "M", candidate],
        "H": ["F15", candidate],
    }[split]
    protocol = dict(
        **IDENTITY,
        split=split,
        seed_list_sha256=digest(SEEDS[split]),
        freeze=freeze,
        holdout_sha256=H_HASH,
        methods=methods,
        review_enabled=False,
        detector=detector,
    )
    runs = []
    for ordinal, seed in enumerate(SEEDS[split]):
        i = ordinal % len(methods)
        for method in methods[i:] + methods[:i]:
            runs.append(
                dict(
                    seed=seed,
                    method=method,
                    status="NOT_RUN",
                    schedule=freeze["schedule"][ordinal] if method == "M" else None,
                    threshold=freeze["pace_threshold"] if method == "PACE15" else None,
                )
            )
    return dict(dry_run=True, protocol=protocol, config_sha256=digest(protocol), runs=runs)


def verify_plan(plan):
    p = plan["protocol"]
    require(p["split"] in SEEDS, "unknown split")
    expected = build(p["split"], p["freeze"], detector=protocol_detector(p))
    if "detector" not in p:
        # Pre-versioned L/D1 plans used the original strict selector only.
        del expected["protocol"]["detector"]
        expected["config_sha256"] = digest(expected["protocol"])
    require(plan == expected, "plan mismatch")

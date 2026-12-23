"""Deterministic Hard Subset selector for closed-loop post-training (CPU-only)."""

import argparse
import math
from pathlib import Path

import numpy as np

from experiments.transfer_events.common import (
    COLLECTION_HASH,
    FINAL,
    H_HASH,
    ROOT,
    checked,
    digest,
    read,
    require,
    save,
)
from experiments.transfer_events.plan import SEEDS, preview

VERSION = "v2.0.0-alpha.1"
CANDIDATE_START = 2026122400
CANDIDATE_COUNT = 2000
FAR_TGT_X_MIN = 0.190
FAR_BINS = (
    ("190_205", 0.190, 0.205),
    ("205_220", 0.205, 0.220),
    ("220_235", 0.220, 0.235),
    ("235_250", 0.235, 0.2500001),
)
PER_FAR_BIN = 5
N_FAR_PLACEMENT = len(FAR_BINS) * PER_FAR_BIN  # 20
N_EDGE_POSE = 20
DEFAULT_OUTPUT = ROOT / "experiments/closed_loop_rl/hard_subset.json"


def signature_mm(seed):
    """1 mm rounded (box_x, box_y, tgt_x, tgt_y) geometry signature matching plan.py."""
    bx, by, _, tx, ty = preview(seed)
    return [round(1000 * w) for w in (bx, by, tx, ty)]


def excluded_seeds():
    """Return all seeds barred from RL_TRAIN / RL_VAL (H, L, D1, D2, collection manifest)."""
    manifest = read(checked(FINAL / "collection-manifest.json", COLLECTION_HASH))
    collection = (
        set(manifest["blocked_original_seeds"])
        | set(range(1000, 1155))
        | {int(r["seed"]) for r in manifest["accepted"]}
    )
    transfer_reserved = set(SEEDS["L"]) | set(SEEDS["H"]) | set(SEEDS["D1"]) | set(SEEDS["D2"])
    combined = collection | transfer_reserved
    return dict(
        L=set(SEEDS["L"]),
        H=set(SEEDS["H"]),
        D1=set(SEEDS["D1"]),
        D2=set(SEEDS["D2"]),
        collection=collection,
        all=combined,
    )


def geometry_record(seed):
    """Pure-CPU deterministic scene geometry features derived from plan.preview(seed)."""
    bx, by, yaw, tx, ty = preview(seed)
    # Normalize each uniform sampling range to [-1, 1]; |z| -> 1 at domain boundaries.
    nbx = 2.0 * (bx - (-0.25)) / 0.20 - 1.0
    nby = 2.0 * (by - 0.00) / 0.25 - 1.0
    nyaw = yaw / 0.20
    ntx = 2.0 * (tx - 0.10) / 0.15 - 1.0
    nty = 2.0 * (ty - 0.15) / 0.05 - 1.0

    box_extremity = math.hypot(nbx, nby) / math.sqrt(2.0)
    tgt_extremity = math.hypot(ntx, nty) / math.sqrt(2.0)
    yaw_extremity = abs(nyaw)
    edge_score = 0.50 * box_extremity + 0.30 * tgt_extremity + 0.20 * yaw_extremity

    return dict(
        seed=int(seed),
        box_x=round(float(bx), 8),
        box_y=round(float(by), 8),
        box_yaw=round(float(yaw), 8),
        tgt_x=round(float(tx), 8),
        tgt_y=round(float(ty), 8),
        signature_mm=[round(1000 * w) for w in (bx, by, tx, ty)],
        box_extremity=round(float(box_extremity), 6),
        tgt_extremity=round(float(tgt_extremity), 6),
        yaw_extremity=round(float(yaw_extremity), 6),
        edge_score=round(float(edge_score), 6),
    )


def _serpentine_split(items):
    """Assign ranked items into balanced RL_TRAIN / RL_VAL via ABBA serpentine order."""
    train, val = [], []
    for idx, item in enumerate(items):
        pair_idx = idx // 2
        in_pair = idx % 2
        to_train = (in_pair == 0) if (pair_idx % 2 == 0) else (in_pair == 1)
        (train if to_train else val).append(item)
    return train, val


def _group_stats(records):
    xs = [r["tgt_x"] for r in records]
    bxs = [r["box_x"] for r in records]
    bys = [r["box_y"] for r in records]
    es = [r["edge_score"] for r in records]
    return dict(
        count=len(records),
        tgt_x_min=round(min(xs), 4),
        tgt_x_mean=round(float(np.mean(xs)), 4),
        tgt_x_max=round(max(xs), 4),
        box_x_range=[round(min(bxs), 4), round(max(bxs), 4)],
        box_y_range=[round(min(bys), 4), round(max(bys), 4)],
        edge_score_min=round(min(es), 4),
        edge_score_mean=round(float(np.mean(es)), 4),
        edge_score_max=round(max(es), 4),
    )


def build_hard_subset(start=CANDIDATE_START, count=CANDIDATE_COUNT):
    """Select 40 unseen high-risk seeds (20 far_placement + 20 edge_pose) split 20/20."""
    excl = excluded_seeds()
    excl_all = excl["all"]
    excl_sigs = {tuple(signature_mm(s)) for s in excl_all}

    candidates = []
    seen_sigs = set()
    for seed in range(start, start + count):
        if seed in excl_all:
            continue
        rec = geometry_record(seed)
        sig = tuple(rec["signature_mm"])
        if sig in excl_sigs or sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        candidates.append(rec)

    require(len(candidates) >= N_FAR_PLACEMENT + N_EDGE_POSE, "insufficient candidate seeds")

    # 1. Edge initial pose stratum: top-20 by combined (init_box, tgt, yaw) geometric extremity.
    edge_ranked = sorted(candidates, key=lambda r: (-r["edge_score"], r["seed"]))
    edge_selected = []
    for rec in edge_ranked[:N_EDGE_POSE]:
        item = dict(rec, stratum="edge_pose", far_bin=None)
        edge_selected.append(item)
    edge_ids = {r["seed"] for r in edge_selected}

    # 2. Far-placement stratum: 20 unseen seeds with tgt_x >= 0.190 stratified across 4 bins.
    remaining = [r for r in candidates if r["seed"] not in edge_ids and r["tgt_x"] >= FAR_TGT_X_MIN]
    far_selected = []
    for bin_name, lo, hi in FAR_BINS:
        in_bin = [r for r in remaining if lo <= r["tgt_x"] < hi]
        in_bin.sort(key=lambda r: (r["tgt_x"], r["seed"]))
        require(len(in_bin) >= PER_FAR_BIN, f"insufficient candidates in far bin {bin_name}")
        step = (len(in_bin) - 1) / (PER_FAR_BIN - 1) if PER_FAR_BIN > 1 else 0.0
        idxs = [round(k * step) for k in range(PER_FAR_BIN)]
        for idx in idxs:
            far_selected.append(dict(in_bin[idx], stratum="far_placement", far_bin=bin_name))

    far_selected.sort(key=lambda r: (-r["tgt_x"], r["seed"]))
    edge_selected.sort(key=lambda r: (-r["edge_score"], r["seed"]))

    # Stratified balanced 20/20 split (10 far_placement + 10 edge_pose per split).
    far_train, far_val = _serpentine_split(far_selected)
    edge_train, edge_val = _serpentine_split(edge_selected)

    train_records = [dict(r, split="RL_TRAIN") for r in far_train + edge_train]
    val_records = [dict(r, split="RL_VAL") for r in far_val + edge_val]
    all_records = sorted(train_records + val_records, key=lambda r: (r["split"], r["stratum"], r["seed"]))

    payload = dict(
        version=VERSION,
        candidate_pool=dict(start=start, count=count, eligible=len(candidates)),
        criteria=dict(
            far_placement=dict(
                count=N_FAR_PLACEMENT,
                tgt_x_min=FAR_TGT_X_MIN,
                bins=[[name, lo, round(min(hi, 0.25), 4)] for name, lo, hi in FAR_BINS],
                per_bin=PER_FAR_BIN,
            ),
            edge_pose=dict(
                count=N_EDGE_POSE,
                formula="0.50*box_extremity + 0.30*tgt_extremity + 0.20*yaw_extremity",
            ),
            split_policy="serpentine ABBA within each stratum (10 far_placement + 10 edge_pose per split)",
        ),
        exclusion_check=dict(
            rng_api="numpy.random.RandomState",
            collection_sha256=COLLECTION_HASH,
            holdout_sha256=H_HASH,
            excluded_counts=dict(
                L=len(excl["L"]),
                H=len(excl["H"]),
                D1=len(excl["D1"]),
                D2=len(excl["D2"]),
                collection=len(excl["collection"]),
                total_unique=len(excl_all),
            ),
            overlap_seed_ids=0,
            overlap_geometry_1mm=0,
        ),
        splits=dict(
            RL_TRAIN=[r["seed"] for r in all_records if r["split"] == "RL_TRAIN"],
            RL_VAL=[r["seed"] for r in all_records if r["split"] == "RL_VAL"],
        ),
        strata=dict(
            far_placement=[r["seed"] for r in all_records if r["stratum"] == "far_placement"],
            edge_pose=[r["seed"] for r in all_records if r["stratum"] == "edge_pose"],
        ),
        summary=dict(
            overall=_group_stats(all_records),
            RL_TRAIN=_group_stats([r for r in all_records if r["split"] == "RL_TRAIN"]),
            RL_VAL=_group_stats([r for r in all_records if r["split"] == "RL_VAL"]),
            far_placement=_group_stats([r for r in all_records if r["stratum"] == "far_placement"]),
            edge_pose=_group_stats([r for r in all_records if r["stratum"] == "edge_pose"]),
        ),
        records=all_records,
    )
    payload["manifest_sha256"] = digest(payload)
    return payload


def verify_hard_subset(data_or_path):
    """Fail-closed validation of hard_subset.json against exclusion sets and preview()."""
    data = read(data_or_path) if isinstance(data_or_path, (str, Path)) else dict(data_or_path)
    recorded_hash = data.get("manifest_sha256", "")
    body = {k: v for k, v in data.items() if k != "manifest_sha256"}
    require(digest(body) == recorded_hash, "manifest_sha256 mismatch")

    records = data["records"]
    require(len(records) == N_FAR_PLACEMENT + N_EDGE_POSE == 40, "expected 40 records")
    train_seeds = data["splits"]["RL_TRAIN"]
    val_seeds = data["splits"]["RL_VAL"]
    far_seeds = data["strata"]["far_placement"]
    edge_seeds = data["strata"]["edge_pose"]

    require(len(train_seeds) == 20 and len(val_seeds) == 20, "expected 20/20 split")
    require(len(far_seeds) == 20 and len(edge_seeds) == 20, "expected 20/20 strata")
    require(not set(train_seeds).intersection(val_seeds), "train/val overlap")
    require(not set(far_seeds).intersection(edge_seeds), "strata overlap")
    require(set(train_seeds) | set(val_seeds) == set(far_seeds) | set(edge_seeds), "split/strata mismatch")

    excl = excluded_seeds()
    excl_all = excl["all"]
    excl_sigs = {tuple(signature_mm(s)) for s in excl_all}

    seen_seeds = set()
    seen_sigs = set()
    for rec in records:
        s = rec["seed"]
        require(type(s) is int and s not in seen_seeds, f"duplicate or bad seed {s}")
        require(s not in excl_all, f"seed {s} overlaps excluded pool")
        expected = geometry_record(s)
        for key in ("box_x", "box_y", "box_yaw", "tgt_x", "tgt_y", "signature_mm", "edge_score"):
            require(rec[key] == expected[key], f"geometry mismatch seed {s} field {key}")
        sig = tuple(rec["signature_mm"])
        require(sig not in excl_sigs and sig not in seen_sigs, f"1mm geometry overlap seed {s}")
        if rec["stratum"] == "far_placement":
            require(rec["tgt_x"] >= FAR_TGT_X_MIN, f"far_placement below threshold seed {s}")
        seen_seeds.add(s)
        seen_sigs.add(sig)

    for split_name in ("RL_TRAIN", "RL_VAL"):
        split_recs = [r for r in records if r["split"] == split_name]
        require(sum(r["stratum"] == "far_placement" for r in split_recs) == 10, split_name + " far count")
        require(sum(r["stratum"] == "edge_pose" for r in split_recs) == 10, split_name + " edge count")

    rebuilt = build_hard_subset(
        start=data["candidate_pool"]["start"],
        count=data["candidate_pool"]["count"],
    )
    require(rebuilt == data, "hard_subset.json not reproducible from build_hard_subset")
    return True


def write_hard_subset(output_path=DEFAULT_OUTPUT):
    data = build_hard_subset()
    verify_hard_subset(data)
    save(output_path, data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verify_hard_subset(args.output)
        print("VERIFIED:", args.output)
    else:
        manifest = write_hard_subset(args.output)
        print("WROTE:", args.output, "sha256:", manifest["manifest_sha256"])

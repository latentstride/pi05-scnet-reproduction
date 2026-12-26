"""Deterministic Hard-Tail expert seed pool generator (376-seed zero-leakage, CPU-only)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from experiments.closed_loop_rl.hard_seeds import (
    CANDIDATE_COUNT,
    CANDIDATE_START,
    DEFAULT_OUTPUT as DEFAULT_SUBSET,
    FAR_BINS,
    FAR_TGT_X_MIN,
    excluded_seeds,
    geometry_record,
    signature_mm,
    verify_hard_subset,
)
from experiments.transfer_events.common import (
    COLLECTION_HASH,
    H_HASH,
    ROOT,
    digest,
    read,
    require,
    save,
)

VERSION = "v2.0.0-alpha.7"
HARD_TAIL_START = CANDIDATE_START + CANDIDATE_COUNT  # 2026124400
HARD_TAIL_SCAN_COUNT = 4000
EDGE_SCORE_MIN = 0.8050
EDGE_CANDIDATES_N = 48
EDGE_TARGET_N = 30
FAR_PER_BIN_CANDIDATES = 12
FAR_CANDIDATES_N = len(FAR_BINS) * FAR_PER_BIN_CANDIDATES  # 48
FAR_BIN_QUOTAS = {
    "190_205": 8,
    "205_220": 7,
    "220_235": 7,
    "235_250": 8,
}
FAR_TARGET_N = sum(FAR_BIN_QUOTAS.values())  # 30
TOTAL_TARGET_N = EDGE_TARGET_N + FAR_TARGET_N  # 60
DEFAULT_OUTPUT = ROOT / "experiments/closed_loop_rl/hard_tail_expert_seeds.json"


def excluded_376_seeds(subset_path: str | Path = DEFAULT_SUBSET) -> dict:
    """Return all 376 barred seeds: 206 historical + 130 (H/D1/D2) + 20 RL_TRAIN + 20 RL_VAL."""
    verify_hard_subset(subset_path)
    subset = read(subset_path)
    base = excluded_seeds()
    rl_train = set(int(s) for s in subset["splits"]["RL_TRAIN"])
    rl_val = set(int(s) for s in subset["splits"]["RL_VAL"])
    combined = base["all"] | rl_train | rl_val
    require(len(base["all"]) == 336, f"Expected 336 historical+transfer excluded seeds, got {len(base['all'])}")
    require(len(rl_train) == 20 and len(rl_val) == 20, "Expected 20 RL_TRAIN + 20 RL_VAL")
    require(len(combined) == 376, f"Expected 376 unique excluded seeds, got {len(combined)}")
    return dict(
        L=base["L"],
        H=base["H"],
        D1=base["D1"],
        D2=base["D2"],
        collection=base["collection"],
        RL_TRAIN=rl_train,
        RL_VAL=rl_val,
        historical_plus_transfer=base["all"],
        all=combined,
    )


def _group_stats(records: list[dict]) -> dict:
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


def build_hard_tail_seed_pool(
    *,
    start: int = HARD_TAIL_START,
    count: int = HARD_TAIL_SCAN_COUNT,
    subset_path: str | Path = DEFAULT_SUBSET,
) -> dict:
    """Deterministically select 48 edge_pose + 48 far_placement Hard-Tail expert candidates."""
    excl = excluded_376_seeds(subset_path)
    excl_all = excl["all"]
    excl_sigs = {tuple(signature_mm(s)) for s in excl_all}
    require(len(excl_sigs) == 376, f"Expected 376 unique 1mm signatures in excluded set, got {len(excl_sigs)}")

    eligible = []
    seen_sigs = set()
    for seed in range(int(start), int(start) + int(count)):
        if seed in excl_all:
            continue
        rec = geometry_record(seed)
        sig = tuple(rec["signature_mm"])
        if sig in excl_sigs or sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        eligible.append(rec)

    # 1. edge_pose stratum: strict edge_score >= 0.8050, top-48 by (-edge_score, seed)
    edge_pool = [r for r in eligible if r["edge_score"] >= EDGE_SCORE_MIN]
    edge_pool.sort(key=lambda r: (-r["edge_score"], r["seed"]))
    require(
        len(edge_pool) >= EDGE_CANDIDATES_N,
        f"Need >= {EDGE_CANDIDATES_N} edge_pose candidates with edge_score>={EDGE_SCORE_MIN}, got {len(edge_pool)}",
    )
    edge_selected = [
        dict(rec, stratum="edge_pose", far_bin=None, priority=i)
        for i, rec in enumerate(edge_pool[:EDGE_CANDIDATES_N])
    ]
    edge_ids = {r["seed"] for r in edge_selected}

    # 2. far_placement stratum: exclude edge_selected, tgt_x >= 0.190, 12 evenly-spaced per 4 bins
    remaining_far = [r for r in eligible if r["seed"] not in edge_ids and r["tgt_x"] >= FAR_TGT_X_MIN]
    per_bin_selected: dict[str, list[dict]] = {}
    for bin_name, lo, hi in FAR_BINS:
        in_bin = [r for r in remaining_far if lo <= r["tgt_x"] < hi]
        in_bin.sort(key=lambda r: (r["tgt_x"], r["seed"]))
        require(
            len(in_bin) >= FAR_PER_BIN_CANDIDATES,
            f"Need >= {FAR_PER_BIN_CANDIDATES} candidates in far bin {bin_name}, got {len(in_bin)}",
        )
        step = (len(in_bin) - 1) / (FAR_PER_BIN_CANDIDATES - 1)
        idxs = [round(k * step) for k in range(FAR_PER_BIN_CANDIDATES)]
        require(len(set(idxs)) == FAR_PER_BIN_CANDIDATES, f"Duplicate quantile index in {bin_name}")
        per_bin_selected[bin_name] = [
            dict(in_bin[idx], stratum="far_placement", far_bin=bin_name)
            for idx in idxs
        ]

    # Round-robin across the 4 far bins so collection fills all 4 bins balancedly.
    far_selected = []
    bin_order = [b[0] for b in FAR_BINS]
    for rank_in_bin in range(FAR_PER_BIN_CANDIDATES):
        for bin_name in bin_order:
            item = dict(per_bin_selected[bin_name][rank_in_bin], priority=len(far_selected))
            far_selected.append(item)

    # Interleaved collection schedule (far, edge, far, edge, ...) so partial syncs cover both strata.
    interleaved = []
    for i in range(max(len(far_selected), len(edge_selected))):
        if i < len(far_selected):
            interleaved.append(far_selected[i])
        if i < len(edge_selected):
            interleaved.append(edge_selected[i])

    payload = dict(
        version=VERSION,
        scan_window=dict(
            start=int(start),
            end_exclusive=int(start) + int(count),
            count=int(count),
            eligible_after_376_exclusion=len(eligible),
            edge_ge_min_available=len(edge_pool),
            far_ge_min_available=len(remaining_far),
        ),
        criteria=dict(
            edge_pose=dict(
                candidates=EDGE_CANDIDATES_N,
                target_accepted=EDGE_TARGET_N,
                edge_score_min=EDGE_SCORE_MIN,
                formula="0.50*box_extremity + 0.30*tgt_extremity + 0.20*yaw_extremity",
            ),
            far_placement=dict(
                candidates=FAR_CANDIDATES_N,
                target_accepted=FAR_TARGET_N,
                tgt_x_min=FAR_TGT_X_MIN,
                per_bin_candidates=FAR_PER_BIN_CANDIDATES,
                bins=[[name, lo, round(min(hi, 0.25), 4)] for name, lo, hi in FAR_BINS],
                bin_quotas=dict(FAR_BIN_QUOTAS),
            ),
            total_target_accepted=TOTAL_TARGET_N,
        ),
        exclusion_check=dict(
            rng_api="numpy.random.RandomState",
            collection_sha256=COLLECTION_HASH,
            holdout_sha256=H_HASH,
            hard_subset_sha256=read(subset_path)["manifest_sha256"],
            excluded_376_sha256=digest(sorted(excl_all)),
            excluded_counts=dict(
                historical_collection_plus_L=len(excl["collection"] | excl["L"]),
                transfer_H_D1_D2=len(excl["H"] | excl["D1"] | excl["D2"]),
                RL_TRAIN=len(excl["RL_TRAIN"]),
                RL_VAL=len(excl["RL_VAL"]),
                total_unique=len(excl_all),
            ),
            overlap_seed_ids=0,
            overlap_geometry_1mm=0,
        ),
        strata=dict(
            edge_pose=[r["seed"] for r in edge_selected],
            far_placement=[r["seed"] for r in far_selected],
        ),
        far_bins={bn: [r["seed"] for r in per_bin_selected[bn]] for bn in bin_order},
        summary=dict(
            overall=_group_stats(edge_selected + far_selected),
            edge_pose=_group_stats(edge_selected),
            far_placement=_group_stats(far_selected),
            far_bins={bn: _group_stats(per_bin_selected[bn]) for bn in bin_order},
        ),
        candidates=interleaved,
    )
    payload["manifest_sha256"] = digest(payload)
    return payload


def verify_hard_tail_seed_pool(
    data_or_path: str | Path | dict,
    *,
    subset_path: str | Path = DEFAULT_SUBSET,
) -> bool:
    """Fail-closed verification of hard_tail_expert_seeds.json against all 376 excluded seeds."""
    data = read(data_or_path) if isinstance(data_or_path, (str, Path)) else dict(data_or_path)
    recorded_hash = data.get("manifest_sha256", "")
    body = {k: v for k, v in data.items() if k != "manifest_sha256"}
    require(digest(body) == recorded_hash, "hard_tail manifest_sha256 mismatch")

    cands = data["candidates"]
    require(len(cands) == EDGE_CANDIDATES_N + FAR_CANDIDATES_N == 96, "expected 96 candidates")
    edge_seeds = data["strata"]["edge_pose"]
    far_seeds = data["strata"]["far_placement"]
    require(len(edge_seeds) == EDGE_CANDIDATES_N == 48, "expected 48 edge_pose candidates")
    require(len(far_seeds) == FAR_CANDIDATES_N == 48, "expected 48 far_placement candidates")
    require(not set(edge_seeds).intersection(far_seeds), "edge/far overlap")

    quotas = data["criteria"]["far_placement"]["bin_quotas"]
    require(sum(quotas.values()) == FAR_TARGET_N == 30, "far quotas must sum to 30")
    require(data["criteria"]["edge_pose"]["target_accepted"] == EDGE_TARGET_N == 30, "edge target must be 30")

    excl = excluded_376_seeds(subset_path)
    excl_all = excl["all"]
    excl_sigs = {tuple(signature_mm(s)) for s in excl_all}

    seen_seeds = set()
    seen_sigs = set()
    bin_counts = {b[0]: 0 for b in FAR_BINS}
    for rec in cands:
        s = rec["seed"]
        require(type(s) is int and s not in seen_seeds, f"duplicate or bad seed {s}")
        require(s not in excl_all, f"seed {s} overlaps 376 excluded seeds")
        expected = geometry_record(s)
        for key in ("box_x", "box_y", "box_yaw", "tgt_x", "tgt_y", "signature_mm", "edge_score"):
            require(rec[key] == expected[key], f"geometry mismatch seed {s} field {key}")
        sig = tuple(rec["signature_mm"])
        require(sig not in excl_sigs and sig not in seen_sigs, f"1mm geometry overlap seed {s}")
        if rec["stratum"] == "edge_pose":
            require(rec["edge_score"] >= EDGE_SCORE_MIN, f"edge_pose below threshold seed {s}")
        elif rec["stratum"] == "far_placement":
            require(rec["tgt_x"] >= FAR_TGT_X_MIN, f"far_placement below threshold seed {s}")
            bin_counts[rec["far_bin"]] += 1
        else:
            raise ValueError(f"Unknown stratum {rec['stratum']}")
        seen_seeds.add(s)
        seen_sigs.add(sig)

    require(all(v == FAR_PER_BIN_CANDIDATES for v in bin_counts.values()), f"bad far bin counts {bin_counts}")

    rebuilt = build_hard_tail_seed_pool(
        start=data["scan_window"]["start"],
        count=data["scan_window"]["count"],
        subset_path=subset_path,
    )
    require(rebuilt == data, "hard_tail_expert_seeds.json not reproducible from build_hard_tail_seed_pool")
    return True


def write_hard_tail_seed_pool(output_path: str | Path = DEFAULT_OUTPUT) -> dict:
    data = build_hard_tail_seed_pool()
    verify_hard_tail_seed_pool(data)
    save(output_path, data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verify_hard_tail_seed_pool(args.output)
        print("VERIFIED:", args.output)
    else:
        manifest = write_hard_tail_seed_pool(args.output)
        print("WROTE:", args.output, "sha256:", manifest["manifest_sha256"])

"""Validate the reserved CSV and generate one pending batch. Never runs jobs."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.transfer_events.common import read, require, save, sha
from experiments.transfer_events.plan import SEEDS, build, verify_sets
from experiments.transfer_events.policies import DEFAULT_DETECTOR, DETECTORS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=SEEDS, default="L")
    p.add_argument("--holdout", type=Path, default=Path(os.getenv("AUDIT", ".")) / "holdout100.csv")
    p.add_argument("--detector", choices=DETECTORS, default=DEFAULT_DETECTOR)
    p.add_argument("--freeze", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(verify_sets(a.holdout))
    plan = build(a.split, read(a.freeze) if a.freeze else None, detector=a.detector)
    require(not a.out.exists(), "refuse overwrite")
    save(a.out, plan)
    print("dry-run", a.split, len(plan["runs"]), "pending, executed 0, SHA256", sha(a.out))


if __name__ == "__main__":
    main()

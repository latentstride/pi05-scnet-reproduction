"""Shared immutable references. No model, simulation or device imports."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "research/final_20261126"
BASELINE = "a2ee3569d6ef1186cbd26c246dfe1bd5e3df7936"
H_HASH = "3e4ddf919a112a072f6180150fbed339549b968be3fd0dc60eee6358ad4ed2af"
DASH_HASH = "1733218cd4dfced7fdceab1647f68b4c5b6d4fe8e429972f54764556745a0385"
COLLECTION_HASH = "eb4c027bb804810e6b5b74e5c4c9163ca7ed278a1893ecfccbe085cbf072b17d"
NORM = "c4688e2fb36580dbd8e5c74676d577be01c82ba022b575b14a971c038a85e74b"
INDEX = "f8aa28674f58f4ee14227aec5ecd497b73751ff8da4f0983974f9312b02be38c"
IDENTITY = dict(
    base_revision="17ef545270cf26ed81169893b60f845f80ce6557",
    weights_revision="632223772097a03db1563f7286e04b10a324637b",
    norm_sha256=NORM,
    pace_revision="fd2e624cc19325cc9b20a620c82d51c0d8e25cc1",
    openpi_revision="f4e52e6de4cc487a11585a3a7414d610b2883dae",
    policy_seed=42,
    step=2000,
    denoise_steps=10,
    max_actions=600,
    horizon=50,
)
TIMINGS = ("Early", "Mid", "Late")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def protocol_detector(protocol):
    """Only pre-versioned L/D1 receipts may omit the detector."""
    if "detector" in protocol:
        return protocol["detector"]
    require(protocol["split"] in ("L", "D1"), "missing frozen detector")
    return "strict"


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path, expected):
    require(sha(path) == expected, f"input revision mismatch: {path.name}")
    return path


def deployment_files():
    """Hash the working files, including additions that are absent on main."""
    here = Path(__file__).resolve().parent
    native = ROOT / "experiments/final_clean150_ema"
    paths = [
        *here.glob("*.py"),
        *native.glob("*.py"),
        *here.glob("configs/*.json"),
        ROOT / "notebooks/arx_g4.ipynb",
        FINAL / "native-setup-seed0.json",
        FINAL / "raw-ten-seed-receipts.json",
        FINAL / "trainable-parameters.json",
        FINAL / "norm_stats.json",
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}

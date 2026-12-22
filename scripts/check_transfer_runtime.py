"""Offline, read-only lookup only. Never import model, render or accelerator packages."""

import importlib.util
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.transfer_events.common import (
    FINAL,
    INDEX,
    NORM,
    ROOT,
    deployment_files,
    digest,
    read,
    sha,
)


def inspect():
    audit = Path(os.getenv("AUDIT", "__not_supplied__"))
    archive = Path(os.getenv("ARCHIVE", "__not_supplied__"))
    runtime = Path(
        os.getenv("PI05_RUNTIME_ROOT", archive / "08_原始归档与解包/code-reports/step5-arx-lora")
    )
    pace = Path(os.getenv("PI05_PACE_DIR", audit / "PACE"))
    op = Path(os.getenv("OPENPI_DIR", audit / "Openpi-PACE"))
    base = Path(os.getenv("PI05_BASE_PARAMS", audit / "base-small/handover_block/params"))
    hf = Path(os.getenv("HF_MODEL", archive / "03_最终训练与仿真/HuggingFace备份记录/元数据/model"))
    checks = {}

    def check(folder, names, tag):
        for name in names:
            checks[f"{tag}/{name}"] = (folder / name).is_file()

    check(
        runtime / "scripts/step5_arx",
        [x + ".py" for x in ("model", "serve", "adapter", "data", "train", "config")],
        "step5_arx",
    )
    check(
        op,
        ["src/openpi/models/pi0.py", "packages/openpi-client/src/openpi_client/msgpack_numpy.py"],
        "openpi",
    )
    checks["tokenizer"] = Path(os.getenv("TOKENIZER_FILE", "")).is_file()
    check(
        pace,
        [
            "task_config/demo_clean.yml",
            "task_config/_camera_config.yml",
            "envs/handover_block.py",
            "pace/src/pace/core.py",
        ],
        "PACE",
    )
    for where, folder in [("PACE", pace), ("sibling", audit)]:
        asset = folder / "assets/embodiments/ARX-X5"
        check(asset, ["config.yml", "X5A.urdf"], where)
        if (asset / "X5A.urdf").exists():
            meshes = [asset / e.attrib["filename"] for e in ET.parse(asset / "X5A.urdf").iter("mesh")]
            checks[where + "/meshes"] = bool(meshes) and all(
                p.is_file() and p.stat().st_size for p in meshes
            )
    for file, ref in [("ema.safetensors.index.json", INDEX), ("norm_stats.json", NORM)]:
        checks[file] = (hf / file).is_file() and sha(hf / file) == ref
    if checks["norm_stats.json"]:
        checks["norm_equal"] = read(hf / "norm_stats.json") == read(FINAL / "norm_stats.json")
    sizes = read(ROOT / "experiments/transfer_events/configs/weights.json")
    missing = {
        group: [
            f
            for f, (n, _) in sizes[group].items()
            if not (folder / f).is_file() or (folder / f).stat().st_size != n
        ]
        for group, folder in [("base", base), ("ema", hf)]
    }
    names = "numpy scipy jax jaxlib flax optax orbax safetensors h5py yaml imageio websockets openpi openpi_client mplib sapien pace envs lifecycle sentencepiece".split()
    files = deployment_files()
    return dict(
        files_for_deployment=files,
        patch_sha256=digest(files),
        python=sys.version.split()[0],
        files=checks,
        modules_found={n: importlib.util.find_spec(n) is not None for n in names},
        ffmpeg=bool(shutil.which("ffmpeg")),
        missing_or_size_mismatch=missing,
        imports_executed=False,
        device_tested=False,
    )


if __name__ == "__main__":
    print(json.dumps(inspect(), indent=2))

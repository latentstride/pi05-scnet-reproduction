"""Fail-closed local orchestration for a future dedicated pilot. No provisioning."""

import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import threading
import time
from math import isfinite
from pathlib import Path

from .common import (
    FINAL,
    IDENTITY,
    INDEX,
    NORM,
    ROOT,
    checked,
    deployment_files,
    digest,
    read,
    require,
    save,
    sha,
)
from .plan import build
from .policies import DEFAULT_DETECTOR, DETECTORS
from .summarize_pairs import metadata, validate

HOST = "127.0.0.1"
PORT = 52060
NATIVE = ROOT / "experiments/final_clean150_ema"
PILOT = [0, 3, 5]


def pilot_detector(cfg):
    detector = cfg.get("detector", DEFAULT_DETECTOR)
    require(detector in DETECTORS, "unknown detector")
    return detector


def guard(cfg):
    pilot_detector(cfg)
    seeds = cfg["seeds"]
    require(cfg["enabled"] is True and cfg["stage"] in ("PROBE", "PILOT"), "disabled")
    require(
        seeds == ([] if cfg["stage"] == "PROBE" else PILOT[: len(seeds)])
        and (cfg["stage"] == "PROBE" or 0 < len(seeds) <= 3)
        and all(type(s) is int for s in seeds)
        and cfg["max_runs"] == len(seeds),
        "stage or whitelist",
    )
    for k in (
        "max_minutes",
        "max_cu",
        "cu_rate",
        "reserve_s",
        "episode_s",
        "disk_gib",
        "allocation_start",
    ):
        require(type(cfg[k]) in (int, float) and isfinite(cfg[k]) and cfg[k] > 0, k)
    require(
        cfg["image"]
        and re.fullmatch("[0-9a-f]{40}", cfg["git_sha"])
        and re.fullmatch("[0-9a-f]{64}", cfg["patch_sha256"]),
        "missing runtime identity",
    )
    require(
        cfg["allocation_start"] <= time.time()
        and cfg["operator"]
        and cfg["sources"]
        and cfg["dedicated"] is True,
        "approval",
    )
    require(re.fullmatch("[a-zA-Z0-9_-]+", cfg["run_id"]), "run id")
    require(Path(cfg["store"]).is_absolute() and Path(cfg["store"]).is_dir(), "approved private storage")
    return min(cfg["max_minutes"] * 60, cfg["max_cu"] * 3600 / cfg["cu_rate"]) - (
        time.time() - cfg["allocation_start"]
    )


def stop(process):
    if process and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def wait_ready(process, folder, seconds, handshake):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        require(process.poll() is None, "service exited")
        if (folder / "service/model.json").is_file() and "EMA_MODEL_READY 2000" in (
            folder / "service.log"
        ).read_text(errors="replace"):
            metadata(read(folder / "service/model.json"))
            try:
                with socket.create_connection((HOST, PORT), timeout=1):
                    pass
            except OSError:
                time.sleep(0.25)
                continue
            handshake()
            return
        time.sleep(0.25)
    raise TimeoutError("service not ready")


def package(folder, store, key, valid, record=None):
    """Write to an exclusive directory. Receipt is published only after readback."""
    dest = store / key
    dest.mkdir(parents=True, exist_ok=False)
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    require(
        files and not any(p.is_symlink() or p.suffix in (".safetensors", ".h5", ".env") for p in files),
        "unsafe archive",
    )
    require(all(p.resolve().is_relative_to(folder.resolve()) for p in files), "archive link")
    manifest = {str(p.relative_to(folder)): sha(p) for p in files}
    local = folder.parent / (folder.name + ".tar.gz")
    with tarfile.open(local, "x:gz") as t:
        for p in files:
            t.add(p, arcname=p.relative_to(folder), recursive=False)
    h = sha(local)
    target = dest / "result.tar.gz"
    shutil.copyfile(local, target)
    checked(target, h)
    marker = dict(
        key=key, sha256=h, bytes=target.stat().st_size, files=manifest, valid=valid, record=record
    )
    save(dest / "marker.tmp", marker)
    (dest / "marker.tmp").replace(dest / "complete.json")
    return marker


def resume(store, prefix):
    for dest in sorted(store.glob(prefix + "-*")):
        p = dest / "complete.json"
        if not p.is_file():
            continue
        marker = read(p)
        require(marker["key"] == dest.name, "archive key")
        checked(dest / "result.tar.gz", marker["sha256"])
        if marker["valid"] is True:
            return marker
    return None


def weights(base, hf):
    spec = read(Path(__file__).parent / "configs/weights.json")
    index = read(checked(hf / "ema.safetensors.index.json", INDEX))
    require(read(checked(hf / "norm_stats.json", NORM)) == read(FINAL / "norm_stats.json"), "norm")
    leaves = read(FINAL / "trainable-parameters.json")["leaves"]
    require(
        len(index["weight_map"]) == len(spec["ema"]) == 52
        and set(index["weight_map"]) == {x["path"] for x in leaves}
        and set(index["weight_map"].values()) == set(spec["ema"])
        and sum(x["elements"] for x in leaves) == 872771344,
        "EMA partition",
    )
    for group, folder in [("base", base), ("ema", hf)]:
        for name, (size, h) in spec[group].items():
            require((folder / name).stat().st_size == size, name)
            checked(folder / name, h)


class Pilot:
    def __init__(self, cfg):
        self.cfg = cfg.copy()
        self.deadline = time.monotonic() + guard(cfg)
        self.process = None
        self.monitor = None
        self.closed = False
        self.store = Path(cfg["store"]) / cfg["run_id"]
        self.root = Path("/content/arx/runs") / cfg["run_id"] / str(time.time_ns())
        self.plan = build("L", detector=pilot_detector(cfg))
        self.env = {
            k: v
            for k, v in os.environ.items()
            if k
            in (
                "PATH",
                "HOME",
                "LD_LIBRARY_PATH",
                "PYTHONPATH",
                "VIRTUAL_ENV",
                "VK_ICD_FILENAMES",
                "XDG_RUNTIME_DIR",
                "CUDA_VISIBLE_DEVICES",
            )
        }
        self.env.update(
            XLA_PYTHON_CLIENT_PREALLOCATE="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"
        )
        for k in ("PI05_RUNTIME_ROOT", "PI05_PACE_DIR"):
            self.env[k] = str(Path(cfg[k]).resolve())
        self.python = [str(Path(sys.executable).absolute()), "-u", "-B"]
        self.records = {}
        self.timer = threading.Timer(self.left(), self.close)
        self.timer.daemon = True
        self.timer.start()

    def left(self, extra=0):
        seconds = min(guard(self.cfg), self.deadline - time.monotonic()) - self.cfg["reserve_s"]
        require(not self.closed and seconds > extra, "budget exhausted or closed")
        require(shutil.disk_usage("/content").free >= self.cfg["disk_gib"] * 2**30, "disk")
        return seconds

    def run(self, cmd, log, limit=None):
        with log.open("ab") as stream:
            subprocess.run(
                list(map(str, cmd)),
                cwd=ROOT,
                env=self.env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=min(limit or self.left(), self.left()),
                check=True,
            )

    def hardware(self):
        self.left()
        self.root.mkdir(parents=True)
        self.store.mkdir(parents=True, exist_ok=True)
        self.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv,noheader",
            ],
            self.root / "gpu.log",
        )
        gpu = (self.root / "gpu.log").read_text().strip()
        require(
            len(gpu.splitlines()) == 1 and "RTX PRO 6000" in gpu and "Blackwell" in gpu, "unexpected GPU"
        )
        self.run(
            self.python + ["-m", "pip", "--disable-pip-version-check", "list", "--format=json"],
            self.root / "packages.log",
        )
        self.run(["free", "-h"], self.root / "memory.log")
        self.run(["df", "-h", "/content"], self.root / "disk.log")
        self.run(["nvidia-smi"], self.root / "driver.log")
        self.left()
        with (self.root / "vram_mib.log").open("xb") as log:
            self.monitor = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-l", "1"],
                env=self.env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        self.identity = dict(
            git_sha=self.cfg["git_sha"],
            patch_sha256=self.cfg["patch_sha256"],
            environment_sha256=digest(
                [
                    gpu.split(",")[0],
                    gpu.split(",")[-1],
                    sha(self.root / "packages.log"),
                    sys.version,
                    self.cfg["image"],
                ]
            ),
        )
        save(
            self.root / "hardware.json",
            dict(
                **self.identity,
                python=sys.version,
                gpu=gpu,
                image=self.cfg["image"],
                allocation_start=self.cfg["allocation_start"],
                cu_rate=self.cfg["cu_rate"],
            ),
        )

    def probe(self):
        self.left()
        require((self.root / "hardware.json").is_file(), "hardware first")
        files = self.cfg["files"]
        require(
            files == deployment_files() and digest(files) == self.identity["patch_sha256"],
            "code manifest",
        )
        for name, h in files.items():
            require((ROOT / name).resolve().is_relative_to(ROOT), "code path")
            checked(ROOT / name, h)
        for directory, revision in [
            (ROOT, self.cfg["git_sha"]),
            (Path(self.env["PI05_PACE_DIR"]), IDENTITY["pace_revision"]),
            (Path(self.cfg["OPENPI_DIR"]), IDENTITY["openpi_revision"]),
        ]:
            head = subprocess.check_output(
                ["git", "-C", str(directory), "rev-parse", "HEAD"],
                timeout=min(10, self.left()),
                text=True,
            ).strip()
            require(head == revision, "checkout revision")
        for name, h in read(FINAL / "native-setup-seed0.json")["source_sha256"].items():
            checked(Path(self.env["PI05_PACE_DIR"]) / name, h)
        if shutil.which("vulkaninfo"):
            self.run(["vulkaninfo", "--summary"], self.root / "vulkan.log")
            require("RTX PRO 6000" in (self.root / "vulkan.log").read_text(), "Vulkan")
        else:
            (self.root / "vulkan.log").write_text("Utility missing. Verify device using renderer logs.")
        for mode in ["jax", "render"]:
            self.run(
                self.python + ["-m", "experiments.transfer_events.probes", mode, self.root],
                self.root / (mode + ".log"),
            )

    def model(self, renderer_verified=False):
        self.left()
        require(
            self.cfg["stage"] == "PILOT"
            and renderer_verified is True
            and (self.root / "probe/cameras.json").exists(),
            "render gate",
        )
        require(
            self.process is None and read(self.root / "probe/complete.json")["status"] == "probe_only",
            "probe incomplete or duplicate model",
        )
        base, hf = map(Path, [self.cfg["PI05_BASE_PARAMS"], self.cfg["HF_MODEL"]])
        weights(base, hf)
        self.left()
        with socket.socket() as sock:
            sock.bind((HOST, PORT))
        command = self.python + [
            NATIVE / "serve_ema.py",
            "--project-root",
            ROOT,
            "--runtime-root",
            self.env["PI05_RUNTIME_ROOT"],
            "--base-params",
            base,
            "--hf-weights",
            hf,
            "--norm-stats",
            hf / "norm_stats.json",
            "--step",
            "2000",
            "--host",
            HOST,
            "--port",
            PORT,
            "--output",
            self.root / "service",
        ]
        with (self.root / "service.log").open("xb") as log:
            self.process = subprocess.Popen(
                list(map(str, command)), cwd=ROOT, env=self.env, stdout=log, stderr=subprocess.STDOUT
            )
        save(self.root / "pid.json", dict(pid=self.process.pid))
        wait_ready(
            self.process,
            self.root,
            min(self.left(), 900),
            lambda: self.run(
                self.python + ["-m", "experiments.transfer_events.probes", "forward", self.root],
                self.root / "forward.log",
            ),
        )

    def episode(self, seed):
        cfg = self.cfg
        self.left(cfg["episode_s"])
        require(
            cfg["stage"] == "PILOT" and seed in cfg["seeds"] and seed == PILOT[len(self.records)],
            "out of scope",
        )
        require(self.process.poll() is None and (self.root / "forward.json").is_file(), "forward gate")
        prefix = f"L-F15-{seed}-{self.plan['config_sha256']}-{digest(self.identity)}"
        previous = resume(self.store, prefix)
        if previous:
            self.records[seed] = previous["record"]
        else:
            attempt = 1
            while (self.store / f"{prefix}-{attempt:05d}").exists():
                attempt += 1
            key = f"{prefix}-{attempt:05d}"
            folder = self.root / "L/F15" / key
            folder.mkdir(parents=True)
            out = folder / "native" / f"seed-{seed}"
            start = time.monotonic()
            record = None
            try:
                save(
                    folder / "config.json",
                    dict(
                        **self.identity,
                        method="F15",
                        seed=seed,
                        attempt=attempt,
                        config_sha256=self.plan["config_sha256"],
                        protocol=self.plan["protocol"],
                    ),
                )
                shutil.copytree(self.root / "service", folder / "service")
                self.run(
                    self.python
                    + [
                        "-m",
                        "experiments.transfer_events.run_episode",
                        "--method",
                        "F15",
                        "--detector",
                        self.plan["protocol"]["detector"],
                        ROOT,
                        out,
                        seed,
                        "--runtime-root",
                        self.env["PI05_RUNTIME_ROOT"],
                        "--pace-dir",
                        self.env["PI05_PACE_DIR"],
                        "--chunk-k",
                        15,
                        "--max-actions",
                        600,
                        "--port",
                        PORT,
                    ],
                    folder / "client.log",
                    cfg["episode_s"],
                )
                save(
                    folder / "runtime.json",
                    dict(wall_seconds=time.monotonic() - start, exit_code=0, **self.identity),
                )
                self.run(self.python + [NATIVE / "summarize_native.py", folder], folder / "summary.log")
                record = validate(folder, self.plan, self.plan["runs"][PILOT.index(seed)])
            except Exception as exc:
                save(folder / "error.json", dict(error=type(exc).__name__, utc_epoch=time.time()))
                raise
            finally:
                shutil.copyfile(self.root / "service.log", folder / "service.log")
                package(folder, self.store, key, record is not None, record)
            self.records[seed] = record
        old = read(FINAL / "raw-ten-seed-receipts.json")[str(seed)]
        r = self.records[seed]
        require(
            (old["native_success"], old["actions"]) == (r["success"], r["actions"]),
            "historical discrepancy, pause for review",
        )

    def close(self):
        self.closed = True
        self.timer.cancel()
        try:
            stop(self.process)
        finally:
            stop(self.monitor)

    def finish(self):
        self.close()
        if not self.root.exists():
            return
        elapsed = time.time() - self.cfg["allocation_start"]
        lines = [
            "# G4 pilot",
            f"Occupied through report start {elapsed:.1f} s, estimated CU {elapsed * self.cfg['cu_rate'] / 3600:.4f}. Check final balance after release.",
            "Layer receipts "
            + str(
                [
                    f
                    for f in ("hardware.json", "jax.json", "probe/cameras.json", "forward.json")
                    if (self.root / f).exists()
                ]
            ),
        ]
        samples = self.root / "vram_mib.log"
        if samples.exists():
            values = [int(s) for s in samples.read_text().splitlines() if s.strip().isdigit()]
            lines.append(f"Sampled device memory peak (MiB, 1 s sampling): {max(values, default=None)}")
        for seed, r in self.records.items():
            lines.append(
                f"- {seed} success={r['success']} rows={r['actions']} wall_s={r['wall']:.2f} queries/100={100 * r['queries'] / r['actions']:.2f}"
            )
        if self.records:
            times = [r["wall"] for r in self.records.values()]
            lines.append(
                f"Seven more, serial client-only range {7 * min(times):.0f}–{7 * max(times):.0f} s. Excludes cold start, packing, retries and idle time."
            )
        (self.root / "pilot_report.md").write_text("\n".join(lines) + "\n")
        diagnostics = self.root / "diagnostics"
        diagnostics.mkdir(exist_ok=True)
        for f in self.root.iterdir():
            if f.is_file():
                shutil.copyfile(f, diagnostics / f.name)
        probe = self.root / "probe"
        if probe.exists():
            for name in ("cameras.json", "complete.json", "setup.json"):
                if (probe / name).exists():
                    shutil.copyfile(probe / name, diagnostics / ("probe-" + name))
        package(diagnostics, self.store, "diagnostics-" + self.root.name, False)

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
from .plan import SEEDS, build
from .policies import DEFAULT_DETECTOR, DETECTORS
from .summarize_pairs import CAMERAS, metadata, summarize, validate

HOST = "127.0.0.1"
PORT = 52060
NATIVE = ROOT / "experiments/final_clean150_ema"
PILOT = [0, 3, 5]
L_SEEDS = list(SEEDS["L"])
STAGES = ("PROBE", "PILOT", "L")
SUPPORTED_GPUS = ("RTX PRO 6000", "A100")


def pilot_detector(cfg):
    detector = cfg.get("detector", DEFAULT_DETECTOR)
    require(detector in DETECTORS, "unknown detector")
    return detector


def guard(cfg):
    pilot_detector(cfg)
    seeds = cfg["seeds"]
    stage = cfg["stage"]
    require(cfg["enabled"] is True and stage in STAGES, "disabled")
    if stage == "PROBE":
        allowed = seeds == []
    elif stage == "PILOT":
        allowed = 0 < len(seeds) <= len(PILOT) and seeds == PILOT[: len(seeds)]
    else:
        allowed = 0 < len(seeds) <= len(L_SEEDS) and seeds == L_SEEDS[: len(seeds)]
    require(
        allowed and all(type(s) is int for s in seeds) and cfg["max_runs"] == len(seeds),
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


def resolve_session_config(
    enabled,
    stage,
    max_cu,
    max_minutes,
    *,
    seeds=None,
    max_runs=0,
    approval_path=Path("/content/arx/approval.json"),
    reference=None,
):
    """Merge the 3 notebook switches with /content/arx/approval.json and validate fail-closed."""
    require(enabled is True and stage in STAGES, "未授权")
    raw = read(approval_path)
    cfg = dict(raw)
    template_mode = raw.get("enabled") is False and raw.get("stage") in ("NONE", "", None)

    eff_seeds = list(seeds or [])
    eff_runs = max_runs
    if stage == "L" and not eff_seeds and eff_runs == 0:
        eff_seeds = list(L_SEEDS)
        eff_runs = len(eff_seeds)
    elif stage == "PROBE":
        eff_seeds = []
        eff_runs = 0

    cu_rate = cfg.get("cu_rate", 0)
    eff_cu, eff_minutes = max_cu, max_minutes
    if eff_cu > 0 and eff_minutes == 0 and type(cu_rate) in (int, float) and cu_rate > 0:
        eff_minutes = eff_cu * 60.0 / cu_rate
    elif eff_minutes > 0 and eff_cu == 0 and type(cu_rate) in (int, float) and cu_rate > 0:
        eff_cu = eff_minutes * cu_rate / 60.0

    desired = dict(
        enabled=enabled,
        stage=stage,
        seeds=eff_seeds,
        max_cu=eff_cu,
        max_minutes=eff_minutes,
        max_runs=eff_runs,
    )
    if template_mode:
        cfg.update(desired)
    else:
        for k, v in desired.items():
            if k in ("max_cu", "max_minutes"):
                require(abs(float(cfg[k]) - float(v)) <= 1e-6, "授权不匹配: " + k)
            else:
                require(cfg[k] == v, "授权不匹配: " + k)

    if not cfg.get("allocation_start"):
        cfg["allocation_start"] = reference["allocation_start"] if reference else time.time()
    if not cfg.get("files") or not cfg.get("patch_sha256"):
        files = deployment_files()
        cfg["files"] = files
        cfg["patch_sha256"] = digest(files)
    if not cfg.get("git_sha"):
        cfg["git_sha"] = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, timeout=10
        ).strip()
    if cfg.get("store"):
        Path(cfg["store"]).mkdir(parents=True, exist_ok=True)
    require(guard(cfg) > cfg["reserve_s"], "预算不足")
    return cfg


def verify_probe(root):
    """Verify automated PROBE artifacts before launching GPU inference in stage L."""
    jax_info = read(root / "jax.json")
    require(jax_info.get("backend") == "gpu", "JAX GPU probe missing")
    cams = read(root / "probe/cameras.json")
    require(set(cams) == set(CAMERAS), "probe camera set")
    for name in CAMERAS:
        info = cams[name]
        require(info["std"] > 0 and info["black"] < 0.99, "blank probe camera " + name)
    comp = read(root / "probe/complete.json")
    require(comp.get("status") == "probe_only" and comp.get("physics_ticks", 0) > 0, "probe ticks")
    require((root / "probe/head.mp4").stat().st_size > 8, "probe video")
    return True


def fetch_weights(cfg, base, hf):
    """Fetch pinned base and EMA weights only when explicitly enabled and locally missing."""
    try:
        weights(base, hf)
        return
    except (OSError, ValueError):
        if not cfg.get("auto_fetch_weights"):
            raise
    base_repo = cfg.get("base_repo") or os.environ.get("PI05_BASE_REPO", "")
    ema_repo = cfg.get("ema_repo") or os.environ.get("PI05_EMA_REPO", "")
    require(bool(base_repo) and bool(ema_repo), "auto_fetch_weights requires base_repo and ema_repo")
    from huggingface_hub import snapshot_download

    token = os.environ.get("HF_TOKEN") or None
    base_parent = base.parents[1] if base.name == "params" and base.parent.name == "handover_block" else base
    base_parent.mkdir(parents=True, exist_ok=True)
    hf.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=base_repo,
        revision=IDENTITY["base_revision"],
        allow_patterns=["handover_block/params/**"],
        local_dir=str(base_parent),
        token=token,
    )
    snapshot_download(
        repo_id=ema_repo,
        revision=IDENTITY["weights_revision"],
        allow_patterns=["ema.safetensors.index.json", "ema-*.safetensors", "norm_stats.json"],
        local_dir=str(hf),
        token=token,
    )
    weights(base, hf)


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
                "__EGL_VENDOR_LIBRARY_FILENAMES",
                "XDG_RUNTIME_DIR",
                "XDG_CACHE_HOME",
                "OPENPI_DATA_HOME",
                "HF_HOME",
                "JAX_COMPILATION_CACHE_DIR",
                "CUDA_VISIBLE_DEVICES",
            )
        }
        self.env.update(
            XLA_PYTHON_CLIENT_PREALLOCATE="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"
        )
        for k in ("PI05_RUNTIME_ROOT", "PI05_PACE_DIR"):
            self.env[k] = str(Path(cfg[k]).resolve())
        openpi_dir = Path(cfg["OPENPI_DIR"]).resolve()
        extra_paths = [
            str(Path(self.env["PI05_RUNTIME_ROOT"])),
            str(openpi_dir / "src"),
            str(openpi_dir / "packages/openpi-client/src"),
            str(Path(self.env["PI05_PACE_DIR"]) / "pace/src"),
        ]
        if self.env.get("PYTHONPATH"):
            extra_paths.append(self.env["PYTHONPATH"])
        self.env["PYTHONPATH"] = os.pathsep.join(extra_paths)
        self.python = [str(Path(sys.executable).absolute()), "-u", "-B"]
        self.records = {}
        self.discrepancies = {}
        self.report_paths = {}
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
            len(gpu.splitlines()) == 1 and any(tag in gpu for tag in SUPPORTED_GPUS),
            "unexpected GPU: " + gpu,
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
            vk_text = (self.root / "vulkan.log").read_text()
            require(any(tag in vk_text for tag in SUPPORTED_GPUS), "Vulkan")
        else:
            (self.root / "vulkan.log").write_text("Utility missing. Verify device using renderer logs.")
        for mode in ["jax", "render"]:
            self.run(
                self.python + ["-m", "experiments.transfer_events.probes", mode, self.root],
                self.root / (mode + ".log"),
            )

    def model(self, renderer_verified=False):
        self.left()
        stage = self.cfg["stage"]
        require(stage in ("PILOT", "L") and (self.root / "probe/cameras.json").exists(), "render gate")
        if stage == "PILOT":
            require(renderer_verified is True, "render gate")
        else:
            require(renderer_verified is True or verify_probe(self.root), "probe verification failed")
        require(
            self.process is None and read(self.root / "probe/complete.json")["status"] == "probe_only",
            "probe incomplete or duplicate model",
        )
        base, hf = map(Path, [self.cfg["PI05_BASE_PARAMS"], self.cfg["HF_MODEL"]])
        fetch_weights(self.cfg, base, hf)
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
            cfg["stage"] in ("PILOT", "L")
            and seed in cfg["seeds"]
            and seed == L_SEEDS[len(self.records)],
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
                record = validate(folder, self.plan, self.plan["runs"][L_SEEDS.index(seed)])
            except Exception as exc:
                save(folder / "error.json", dict(error=type(exc).__name__, utc_epoch=time.time()))
                raise
            finally:
                shutil.copyfile(self.root / "service.log", folder / "service.log")
                package(folder, self.store, key, record is not None, record)
            self.records[seed] = record
        old = read(FINAL / "raw-ten-seed-receipts.json")[str(seed)]
        r = self.records[seed]
        if (old["native_success"], old["actions"]) != (r["success"], r["actions"]):
            self.discrepancies[str(seed)] = dict(
                historical=dict(success=old["native_success"], actions=old["actions"]),
                observed=dict(success=r["success"], actions=r["actions"]),
            )
            save(self.root / "discrepancies.json", self.discrepancies)
            strict_match = cfg.get("strict_historical_match", cfg["stage"] == "PILOT")
            require(not strict_match, "historical discrepancy, pause for review")

    def analyze(self):
        """Run summarize_pairs and L-stage prediction diagnostics on completed episodes."""
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from scripts.audit_l_stage_predictions import write_diagnostics

        plan_path = self.root / "L-plan.json"
        save(plan_path, self.plan)
        episode_dirs = [p for p in (self.root / "L").glob("*/*") if p.is_dir()]
        summary = summarize(self.plan, episode_dirs)
        summary_path = self.root / "l_stage_summary.json"
        save(summary_path, summary)
        _, diag_json, diag_md = write_diagnostics(self.root, self.root)
        self.report_paths = dict(
            plan=str(plan_path),
            summary=str(summary_path),
            diagnostics_json=str(diag_json),
            diagnostics_md=str(diag_md),
        )
        return self.report_paths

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
        if self.records:
            try:
                self.analyze()
            except Exception as exc:
                (self.root / "diagnostics_error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
        elapsed = time.time() - self.cfg["allocation_start"]
        lines = [
            f"# G4 {self.cfg['stage']} report",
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
        if self.discrepancies:
            lines.append(f"Historical discrepancies logged: {sorted(self.discrepancies)}")
        if self.records and len(self.records) < len(L_SEEDS):
            rem = len(L_SEEDS) - len(self.records)
            times = [r["wall"] for r in self.records.values()]
            lines.append(
                f"{rem} more, serial client-only range {rem * min(times):.0f}–{rem * max(times):.0f} s. Excludes cold start, packing, retries and idle time."
            )
        if self.report_paths:
            lines.append("Reports: " + str(self.report_paths))
        report_path = self.root / "pilot_report.md"
        report_path.write_text("\n".join(lines) + "\n")
        self.report_paths["pilot_report"] = str(report_path)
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
        reports_dir = self.store / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        for name in (
            "pilot_report.md",
            "L-plan.json",
            "l_stage_summary.json",
            "l_stage_diagnostics.json",
            "l_stage_diagnostics.md",
            "discrepancies.json",
        ):
            src = self.root / name
            if src.is_file():
                shutil.copyfile(src, reports_dir / name)
        package(diagnostics, self.store, "diagnostics-" + self.root.name, False)
        return self.report_paths

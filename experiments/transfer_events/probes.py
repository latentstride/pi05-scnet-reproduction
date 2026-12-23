"""Future isolated probes. Only called from an explicitly enabled pilot."""

import sys
import time
from pathlib import Path

import numpy as np

from .common import ROOT, read, require, save
from .observations import valid
from .summarize_pairs import CAMERAS, cameras, metadata


def probe(request, env, out, video, current):
    cameras(request["images"])
    state = valid(request["state"], (14,))
    require(env.step_lim == 600 and env.scene.get_timestep() > 0, "environment")
    np.savez_compressed(out / "probe.npz", state=state, prompt=request["prompt"], **request["images"])
    save(
        out / "cameras.json",
        {
            k: dict(std=float(x.std()), black=float((x == 0).mean()))
            for k, x in request["images"].items()
        },
    )
    current.update(action_index=0)
    env.take_action(state.copy(), action_type="qpos")
    video.append_data(env.get_obs()["observation"]["head_camera"]["rgb"])
    require(env.take_action_cnt == 1, "qpos probe")


def forward(folder):
    from openpi_client import msgpack_numpy as codec
    from websockets.sync.client import connect

    with np.load(folder / "probe/probe.npz", allow_pickle=False) as data:
        request = dict(
            state=data["state"],
            images={k: data[k] for k in CAMERAS},
            prompt=str(data["prompt"]),
            query_index=0,
        )
    with connect(
        "ws://127.0.0.1:52060", compression=None, proxy=None, ping_interval=None, open_timeout=15
    ) as sock:
        info = codec.unpackb(sock.recv(timeout=30))
        metadata(info)
        require(info == read(folder / "service/model.json"), "handshake mismatch")
        timings = []
        for _ in range(2):
            start = time.monotonic()
            sock.send(codec.packb(request))
            actions = codec.unpackb(sock.recv(timeout=300))["actions"]
            valid(actions, (50, 14))
            timings.append(time.monotonic() - start)
        save(folder / "forward.json", dict(query_index=0, cold_s=timings[0], warm_s=timings[1]))


if __name__ == "__main__":
    mode, folder = sys.argv[1:]
    folder = Path(folder)
    if mode == "jax":
        import jax
        import jax.numpy as jnp

        require(
            jax.default_backend() == "gpu"
            and len(jax.devices()) == 1
            and any(tag in jax.devices()[0].device_kind for tag in ("6000", "A100")),
            "JAX backend: " + str(jax.devices()),
        )
        x = jnp.ones((8, 8))
        require(np.isfinite(np.array((x @ x).block_until_ready())).all(), "JAX compute")
        save(
            folder / "jax.json", dict(backend=jax.default_backend(), device=jax.devices()[0].device_kind)
        )
    elif mode == "render":
        sys.path.insert(0, str(ROOT / "experiments/final_clean150_ema"))
        import evaluate_native

        evaluate_native.main(argv=[str(ROOT), str(folder / "probe"), "0"], probe=probe)
        require(
            read(folder / "probe/complete.json")["physics_ticks"] > 0
            and (folder / "probe/head.mp4").stat().st_size > 8,
            "probe logs",
        )
    elif mode == "forward":
        forward(folder)
    else:
        raise ValueError(mode)

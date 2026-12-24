"""Single-episode rollout runner wrapping untouched evaluate_native.py with sampling controls.

Supports deterministic per-rollout diffusion noise resampling via query_index offset
(exploiting Session.infer's `fold_in(key(42), query_index)` without restarting serve_ema.py)
plus optional chunk-coherent arm-only Gaussian exploration offsets with wrist-roll scaling
(grippers 6, 13 are never perturbed).
"""

import argparse
import hashlib
import math
import sys
from pathlib import Path

import numpy as np

from experiments.transfer_events.common import ROOT, require, save

BASELINE_POLICY_SEED = 42
ARM_INDICES = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)
WRIST_ROLL_INDICES = (5, 12)
GRIPPER_INDICES = (6, 13)
DEFAULT_NOISE_MODE = "chunk_coherent"
VALID_NOISE_MODES = ("chunk_coherent",)
DEFAULT_WRIST_ROLL_SCALE = 0.25
MAX_SERVER_QUERY_INDEX = 2**32 - 1
MAX_EPISODE_QUERIES = 1000


def _atomic_save(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    save(tmp, obj)
    tmp.replace(path)


def compute_query_offset(policy_seed, rollout_index=0):
    """Map (policy_seed, rollout_index) to a collision-free query_index offset.

    Baseline `(policy_seed=42, rollout_index=0)` maps to exact offset `0` so
    baseline M1 rollouts are bit-for-bit identical to L-stage F15 evaluation.
    """
    require(type(policy_seed) is int and policy_seed >= 0, "policy_seed must be non-negative int")
    require(type(rollout_index) is int and rollout_index >= 0, "rollout_index must be non-negative int")
    if policy_seed == BASELINE_POLICY_SEED and rollout_index == 0:
        return 0
    payload = f"closed_loop_rl:v2:ps={policy_seed}:ri={rollout_index}".encode()
    raw = int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")
    # Reserve [0, 10_000) for baseline queries and leave headroom for MAX_EPISODE_QUERIES.
    span = (2**31 - MAX_EPISODE_QUERIES) // MAX_EPISODE_QUERIES - 10
    block = 10 + (raw % span)
    offset = int(block * MAX_EPISODE_QUERIES)
    require(0 < offset <= MAX_SERVER_QUERY_INDEX - MAX_EPISODE_QUERIES, "query_offset overflow")
    return offset


def transform_request(request, *, query_offset):
    """Return a copy of the inference request with shifted query_index for diffusion resampling."""
    require(type(query_offset) is int and query_offset >= 0, "bad query_offset")
    q = request["query_index"]
    require(type(q) is int and 0 <= q < MAX_EPISODE_QUERIES, f"unexpected query_index {q}")
    shifted = q + query_offset
    require(0 <= shifted <= MAX_SERVER_QUERY_INDEX, "shifted query_index overflow")
    out = dict(request)
    out["query_index"] = shifted
    return out


def perturb_actions(
    actions,
    *,
    rng,
    action_noise_std,
    noise_mode=DEFAULT_NOISE_MODE,
    wrist_roll_scale=DEFAULT_WRIST_ROLL_SCALE,
):
    """Apply chunk-coherent Gaussian offset to arm joints only; grippers 6, 13 stay exact.

    Samples a single (1, 12) arm-joint offset per H50 action chunk and broadcasts it across
    all 50 rows so logged & executed trajectories remain temporally smooth without sawtooth
    jitter. Wrist-roll channels (5, 12) are scaled by `wrist_roll_scale` (default 0.25).
    """
    arr = np.asarray(actions, dtype=np.float64).copy()
    require(arr.shape == (50, 14) and bool(np.isfinite(arr).all()), "expected finite (50, 14) actions")
    require(math.isfinite(action_noise_std) and action_noise_std >= 0.0, "bad action_noise_std")
    require(noise_mode in VALID_NOISE_MODES, f"unsupported noise_mode: {noise_mode}")
    require(
        math.isfinite(wrist_roll_scale) and 0.0 <= wrist_roll_scale <= 1.0,
        "wrist_roll_scale must be in [0, 1]",
    )
    if action_noise_std == 0.0:
        return arr
    scales = np.array(
        [wrist_roll_scale if idx in WRIST_ROLL_INDICES else 1.0 for idx in ARM_INDICES],
        dtype=np.float64,
    ).reshape(1, len(ARM_INDICES))
    noise = rng.normal(0.0, action_noise_std, size=(1, len(ARM_INDICES))) * scales
    arr[:, list(ARM_INDICES)] += noise
    return arr


class SamplingSocketProxy:
    """Transparent proxy around a sync websocket applying query_offset & chunk-coherent arm offset."""

    def __init__(
        self,
        inner,
        *,
        codec,
        query_offset=0,
        action_noise_std=0.0,
        noise_seed=42,
        noise_mode=DEFAULT_NOISE_MODE,
        wrist_roll_scale=DEFAULT_WRIST_ROLL_SCALE,
    ):
        require(noise_mode in VALID_NOISE_MODES, f"unsupported noise_mode: {noise_mode}")
        require(
            math.isfinite(wrist_roll_scale) and 0.0 <= wrist_roll_scale <= 1.0,
            "wrist_roll_scale must be in [0, 1]",
        )
        self._inner = inner
        self._codec = codec
        self._query_offset = int(query_offset)
        self._action_noise_std = float(action_noise_std)
        self._noise_mode = str(noise_mode)
        self._wrist_roll_scale = float(wrist_roll_scale)
        self._rng = np.random.default_rng(int(noise_seed))
        self._handshake_done = False

    def __enter__(self):
        self._inner.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        return self._inner.__exit__(exc_type, exc, tb)

    def send(self, payload):
        if self._query_offset == 0:
            return self._inner.send(payload)
        req = self._codec.unpackb(payload)
        shifted = transform_request(req, query_offset=self._query_offset)
        return self._inner.send(self._codec.packb(shifted))

    def recv(self, *args, **kwargs):
        raw = self._inner.recv(*args, **kwargs)
        if not self._handshake_done:
            self._handshake_done = True
            return raw
        if self._action_noise_std == 0.0 or isinstance(raw, str):
            return raw
        reply = self._codec.unpackb(raw)
        if isinstance(reply, dict) and "actions" in reply:
            reply = dict(reply)
            reply["actions"] = perturb_actions(
                reply["actions"],
                rng=self._rng,
                action_noise_std=self._action_noise_std,
                noise_mode=self._noise_mode,
                wrist_roll_scale=self._wrist_roll_scale,
            )
            return self._codec.packb(reply)
        return raw


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--runtime-root", required=True, type=Path)
    parser.add_argument("--pace-dir", required=True, type=Path)
    parser.add_argument("--port", type=int, default=52060)
    parser.add_argument("--chunk-k", type=int, choices=(4, 8, 15, 25), default=15)
    parser.add_argument("--max-actions", type=int, default=600)
    parser.add_argument("--policy-seed", type=int, default=BASELINE_POLICY_SEED)
    parser.add_argument("--rollout-index", type=int, default=0)
    parser.add_argument("--action-noise-std", type=float, default=0.0)
    parser.add_argument("--noise-mode", choices=VALID_NOISE_MODES, default=DEFAULT_NOISE_MODE)
    parser.add_argument("--wrist-roll-scale", type=float, default=DEFAULT_WRIST_ROLL_SCALE)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    offset = compute_query_offset(args.policy_seed, args.rollout_index)
    require(
        math.isfinite(args.action_noise_std) and 0.0 <= args.action_noise_std <= 0.05,
        "action_noise_std must be in [0, 0.05]",
    )
    require(
        math.isfinite(args.wrist_roll_scale) and 0.0 <= args.wrist_roll_scale <= 1.0,
        "wrist_roll_scale must be in [0, 1]",
    )

    native_dir = ROOT / "experiments/final_clean150_ema"
    if str(native_dir) not in sys.path:
        sys.path.insert(0, str(native_dir))

    import evaluate_native
    from openpi_client import msgpack_numpy
    import websockets.sync.client as ws_client

    orig_connect = ws_client.connect
    noise_seed = int(
        hashlib.sha256(
            f"act_noise:{args.seed}:{args.policy_seed}:{args.rollout_index}".encode()
        ).hexdigest()[:8],
        16,
    )

    def wrapped_connect(*c_args, **c_kwargs):
        sock = orig_connect(*c_args, **c_kwargs)
        if offset == 0 and args.action_noise_std == 0.0:
            return sock
        return SamplingSocketProxy(
            sock,
            codec=msgpack_numpy,
            query_offset=offset,
            action_noise_std=args.action_noise_std,
            noise_seed=noise_seed,
            noise_mode=args.noise_mode,
            wrist_roll_scale=args.wrist_roll_scale,
        )

    ws_client.connect = wrapped_connect
    try:
        eval_argv = [
            str(args.project_root),
            str(args.out),
            str(args.seed),
            "--runtime-root",
            str(args.runtime_root),
            "--pace-dir",
            str(args.pace_dir),
            "--port",
            str(args.port),
            "--chunk-k",
            str(args.chunk_k),
            "--max-actions",
            str(args.max_actions),
        ]
        evaluate_native.main(argv=eval_argv)
    finally:
        ws_client.connect = orig_connect

    _atomic_save(
        args.out / "rollout_config.json",
        dict(
            scene_seed=args.seed,
            policy_seed=args.policy_seed,
            rollout_index=args.rollout_index,
            query_offset=offset,
            action_noise_std=args.action_noise_std,
            noise_mode=args.noise_mode,
            wrist_roll_scale=args.wrist_roll_scale,
            noise_seed=noise_seed,
            chunk_k=args.chunk_k,
            max_actions=args.max_actions,
        ),
    )


if __name__ == "__main__":
    main()

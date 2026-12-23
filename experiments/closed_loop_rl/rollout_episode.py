"""Single-episode rollout runner wrapping untouched evaluate_native.py with sampling controls.

Supports deterministic per-rollout diffusion noise resampling via query_index offset
(exploiting Session.infer's `fold_in(key(42), query_index)` without restarting serve_ema.py)
plus optional arm-only Gaussian exploration noise (grippers are never perturbed).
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
GRIPPER_INDICES = (6, 13)
MAX_SERVER_QUERY_INDEX = 2**32 - 1
MAX_EPISODE_QUERIES = 1000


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


def perturb_actions(actions, *, rng, action_noise_std):
    """Apply optional Gaussian exploration noise to arm joints only; grippers stay exact."""
    arr = np.asarray(actions, dtype=np.float64).copy()
    require(arr.shape == (50, 14) and bool(np.isfinite(arr).all()), "expected finite (50, 14) actions")
    require(math.isfinite(action_noise_std) and action_noise_std >= 0.0, "bad action_noise_std")
    if action_noise_std == 0.0:
        return arr
    noise = rng.normal(0.0, action_noise_std, size=(arr.shape[0], len(ARM_INDICES)))
    arr[:, list(ARM_INDICES)] += noise
    return arr


class SamplingSocketProxy:
    """Transparent proxy around a sync websocket applying query_offset & arm-only noise."""

    def __init__(self, inner, *, codec, query_offset=0, action_noise_std=0.0, noise_seed=42):
        self._inner = inner
        self._codec = codec
        self._query_offset = int(query_offset)
        self._action_noise_std = float(action_noise_std)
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
                reply["actions"], rng=self._rng, action_noise_std=self._action_noise_std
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
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    offset = compute_query_offset(args.policy_seed, args.rollout_index)
    require(
        math.isfinite(args.action_noise_std) and 0.0 <= args.action_noise_std <= 0.05,
        "action_noise_std must be in [0, 0.05]",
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

    save(
        args.out / "rollout_config.json",
        dict(
            scene_seed=args.seed,
            policy_seed=args.policy_seed,
            rollout_index=args.rollout_index,
            query_offset=offset,
            action_noise_std=args.action_noise_std,
            noise_seed=noise_seed,
            chunk_k=args.chunk_k,
            max_actions=args.max_actions,
        ),
    )


if __name__ == "__main__":
    main()

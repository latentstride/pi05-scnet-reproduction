"""Native hook plus a CPU-only harness. No visual review or privileged inputs."""

import argparse
import hashlib
import sys

import numpy as np

from .common import ROOT, require
from .observations import History, Observation, commit_execution
from .policies import DEFAULT_DETECTOR, DETECTORS, METHODS, Config, select_prefix


def fingerprint(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(str((a.shape, a.dtype)).encode() + a.tobytes()).hexdigest()


class Controller:
    def __init__(self, config):
        require(config.detector in DETECTORS, "offline comparison only")
        self.config = config
        self.history = History()

    def choose(self, state, actions, remaining):
        return select_prefix(state, actions, self.history, remaining, self.config)

    def commit(self, state, rows, decision, terminal):
        active = decision.reason in ("event", "schedule")
        previous = self.history
        obs = Observation(tuple(state), decision.k, active, terminal)
        self.history = commit_execution(previous, rows, obs, len(rows))
        return dict(
            method=self.config.method,
            detector=self.config.detector,
            query_index=previous.query_index,
            k_requested=decision.k,
            k_executed=len(rows),
            trigger_used=self.history.used and not previous.used,
            reason=decision.reason,
            **decision.predicted_events,
            **decision.diagnostics,
        )


def virtual_episode(initial, query, config, *, budget=600, success_after=None):
    """Fake qpos sink. A fresh instance per attempt, including retries."""
    require(0 <= budget <= 600, "budget")
    state = np.array(initial)
    controller = Controller(config)
    log, commands = [], []
    while len(commands) < budget:
        q = controller.history.query_index
        actions = query(q, state.copy())
        decision = controller.choose(state, actions, budget - len(commands))
        n = decision.k
        if success_after is not None:
            n = min(n, success_after - len(commands))
        rows = actions[:n].copy()
        commands.extend(rows)
        terminal = len(commands) in (budget, success_after)
        log.append(controller.commit(state, rows, decision, terminal))
        state = rows[-1].copy()
        if terminal:
            break
    return commands, log, "official_success" if len(commands) == success_after else "native_step_limit"


def parse_cli(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--detector", choices=DETECTORS, default=DEFAULT_DETECTOR)
    parser.add_argument("--schedule", type=int, nargs=2)
    parser.add_argument("--threshold", type=float)
    args, rest = parser.parse_known_args(argv)
    config = Config(
        args.method, tuple(args.schedule) if args.schedule else None, args.threshold, args.detector
    )
    return config, rest


def main():
    config, rest = parse_cli()
    sys.path.insert(0, str(ROOT / "experiments/final_clean150_ema"))
    import evaluate_native

    evaluate_native.main(controller=Controller(config), argv=rest)


if __name__ == "__main__":
    main()

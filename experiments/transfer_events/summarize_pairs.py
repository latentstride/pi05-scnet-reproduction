"""Read-only validation of the original native layout plus transfer sidecars."""

import argparse
import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np

from .common import FINAL, TIMINGS, digest, protocol_detector, read, require, sha
from .plan import SEEDS, schedule, verify_plan
from .policies import Config
from .run_episode import Controller

CAMERAS = ("head_camera", "left_camera", "right_camera")


def cameras(images):
    require(set(images) == set(CAMERAS), "camera set")
    for name in CAMERAS:
        x = images[name]
        require(
            x.shape == (240, 320, 3) and x.dtype == np.uint8 and np.std(x) > 0, "invalid RGB " + name
        )
    require(len({images[k].tobytes() for k in CAMERAS}) == 3, "duplicate RGB")


def metadata(model):
    require(
        model["weights"] == "EMA"
        and model["format"] == "safetensors"
        and model["ema_decay"] == 0.99
        and model["denoise_steps"] == 10
        and model["norm_stats"] == read(FINAL / "norm_stats.json"),
        "model identity",
    )


def physics(path, dt):
    require(math.isfinite(dt) and dt > 0, "bad dt")
    tick = -1
    first = None
    query_for_action = []
    both = [0, 0]
    solo = 0
    left = held = transfer = False
    with path.open() as f:
        for line in f:
            frame = json.loads(line)
            tick += 1
            require(
                frame["tick"] == tick and type(frame["native_success"]) is bool,
                f"bad physics tick {tick}",
            )
            require(
                type(frame["support_contact"]) is bool
                and len(frame["bilateral"]) == 2
                and all(type(v) is bool for v in frame["bilateral"])
                and math.isfinite(frame["lift_mm"]),
                f"invalid contacts tick {tick}",
            )
            if tick:
                index = frame["action_index"]
                require(
                    type(index) is int
                    and 0 <= index < 600
                    and index in (len(query_for_action) - 1, len(query_for_action)),
                    f"action gap tick {tick}",
                )
                if index == len(query_for_action):
                    query_for_action.append(frame["query_index"])
                require(
                    type(frame["query_index"]) is int and query_for_action[-1] == frame["query_index"],
                    f"query mismatch tick {tick}",
                )
            if first is None and frame["native_success"]:
                first = tick
            for i in (0, 1):
                both[i] = both[i] + 1 if frame["bilateral"][i] else 0
                if both[i] * dt >= 0.2 and not frame["support_contact"] and frame["lift_mm"] >= 30:
                    held = True
                    if i == 0:
                        left = True
            contact = any(c["role"] and c["role"][0] == "left" for c in frame["contacts"])
            solo = solo + 1 if left and both[1] and not contact and not frame["support_contact"] else 0
            transfer |= solo * dt >= 0.2
    require(tick > 0, "empty or incomplete physics")
    return tick, first, held, transfer, query_for_action


def realized(commands, starts):
    """Reconstruct opportunities in executed targets, independent of predicted pairs."""
    left, right = np.asarray(commands)[:, [6, 13]].T
    pairs = []
    problems = []
    for c in range(2, len(right)):
        if not (right[c - 2] > 0.05 >= max(right[c - 1], right[c])):
            continue
        if max(left[c - 1], left[c]) > 0.05:
            problems.append("order")
            continue
        for r in range(c + 1, len(right)):
            if right[r] > 0.05:
                problems.append("reopen")
                break
            if left[r] - left[r - 1] > 1e-4:
                if (
                    r + 1 < len(left)
                    and right[r + 1] <= 0.05
                    and left[r + 1] > left[r]
                    and left[r + 1] - left[r - 1] > 0.05
                ):
                    pairs.append(dict(c=c, r=r, observed=any(c <= t < r for t in starts)))
                else:
                    problems.append("unconfirmed")
                break
        else:
            problems.append("no_release")
    if not pairs and not problems:
        problems.append("no_close")
    return dict(pairs=pairs, problems=problems)


def validate(root, plan, job):
    verify_plan(plan)
    require(job in plan["runs"], "unplanned method or seed")
    method, seed = job["method"], job["seed"]
    protocol = plan["protocol"]
    cfg = read(root / "config.json")
    require(
        cfg["protocol"] == protocol
        and cfg["config_sha256"] == plan["config_sha256"]
        and cfg["method"] == method
        and cfg["seed"] == seed
        and type(cfg["seed"]) is int,
        "protocol or key mismatch",
    )
    runtime = read(root / "runtime.json")
    require(
        runtime["exit_code"] == 0
        and runtime["wall_seconds"] > 0
        and math.isfinite(runtime["wall_seconds"]),
        "runtime",
    )
    identity = {k: cfg[k] for k in ("git_sha", "patch_sha256", "environment_sha256")}
    for k, v in identity.items():
        require(re.fullmatch("[0-9a-f]{40}" if k == "git_sha" else "[0-9a-f]{64}", v), "identity " + k)
        require(runtime[k] == v, "runtime identity " + k)
        if protocol["freeze"]:
            require(protocol["freeze"][k] == v, "changed " + k)
    require(type(cfg["attempt"]) is int and cfg["attempt"] > 0, "attempt number")
    out = root / "native" / f"seed-{seed}"
    require(list((root / "native").glob("seed-*")) == [out], "extra seed")
    setup = read(out / "setup.json")
    require(
        setup["native_step_limit"] == 600
        and setup["settings"]["task_name"] == "handover_block"
        and setup["settings"]["task_config"] == "demo_clean"
        and setup["settings"]["embodiment"] == ["ARX-X5"] * 2
        and setup["settings"]["embodiment_dis"] == 0.6,
        "setup",
    )
    reference = read(FINAL / "native-setup-seed0.json")
    require(
        setup["source_sha256"] == reference["source_sha256"]
        and abs(setup["dt"] - reference["dt"]) < 1e-8,
        "source or dt",
    )
    for key in ("camera", "domain_randomization"):
        require(setup["settings"][key] == reference["settings"][key], "settings " + key)
    for key, shape in [
        ("initial_block_pose", (7,)),
        ("initial_target_pose", (7,)),
        ("initial_drive", (14,)),
        ("initial_qpos", None),
    ]:
        a = np.asarray(setup[key])
        require(
            (a.shape == shape if shape else a.ndim == 2 and a.shape[0] == 2 and a.shape[1] >= 6)
            and np.isfinite(a).all(),
            key,
        )
    model = read(out / "model.json")
    metadata(model)
    require(model == read(root / "service/model.json"), "handshake")
    require((out / "head.mp4").stat().st_size > 8, "empty video")
    with (out / "head.mp4").open("rb") as f:
        require(f.read(8)[4:] == b"ftyp", "mp4")
    receipt = read(out / "complete.json")
    (row,) = read(root / "native-summary.json")
    require(
        row["model"] == "native"
        and receipt["method"] == method
        and row["seed"] == receipt["seed"] == seed
        and type(receipt["seed"]) is type(row["seed"]) is int
        and row["status"] == receipt["status"] == "finished",
        "invalid result",
    )
    n, q = receipt["actions"], receipt["queries"]
    require(
        type(n) is type(q) is int and 0 < q <= n <= 600 and n == row["actions"] and q == row["queries"],
        "counts",
    )
    ticks, first, held, transfer, query_for_action = physics(out / "physics.jsonl", setup["dt"])
    require(ticks == receipt["physics_ticks"], "truncated physics")
    success = first is not None
    require(
        receipt["native_eval_success"]
        is receipt["native_success"]
        is row["official_check_success"]
        is success,
        f"success mismatch first={first} last={ticks}",
    )
    require(
        receipt["stop_reason"]
        == row["stop_reason"]
        == ("official_success" if success else "native_step_limit")
        and (first == ticks if success else n == 600),
        "invalid stop",
    )
    require(
        receipt["grasped"] is row["grasped"] is held
        and receipt["transferred_to_right"] is row["transferred_to_right"] is transfer,
        "contact metrics",
    )
    decisions = [json.loads(line) for line in (out / "decisions.jsonl").read_text().splitlines()]
    require(len(decisions) == q == len(list((out / "predictions").glob("*.npz"))), "query count")
    agent = Controller(
        Config(method, job["schedule"], job["threshold"], protocol_detector(protocol))
    )
    start = 0
    commands = [setup["initial_drive"]]
    interventions = []
    opportunities = []
    for i, d in enumerate(decisions):
        p = out / "predictions" / f"query-{i:03d}.npz"
        require(
            d["prediction_sha256"] == sha(p)
            and d["action_start"] == start
            and math.isfinite(d["inference_ms"])
            and d["inference_ms"] >= 0,
            "prediction evidence",
        )
        with np.load(p, allow_pickle=False) as archive:
            state, actions = archive["state"], archive["actions"]
            cameras({k: archive[k] for k in CAMERAS})
        if i == 0:
            require(
                np.allclose(state, setup["initial_drive"], atol=1e-6, rtol=0), "initial state vs request"
            )
        decision = agent.choose(state, actions, 600 - start)
        actual = min(decision.k, n - start)
        record = agent.commit(state, actions[:actual], decision, i == q - 1)
        require(type(d.get("query_index")) is int and d["query_index"] == i, "query index")
        require(("detector" in protocol) == ("detector" in d), "receipt detector schema")
        if "detector" not in protocol:
            record.pop("detector")
        require(
            all(k in d and record[k] == d[k] for k in record)
            and ("confirmation_rows" in record) == ("confirmation_rows" in d),
            f"prefix mismatch query {i}",
        )
        if record["trigger_used"]:
            interventions.append([i, decision.k])
        if record.get("positions"):
            opportunities.append([i, record["positions"]])
        commands.extend(actions[:actual])
        start += actual
    require(start == n, "incomplete actions")
    require(
        query_for_action == [i for i, d in enumerate(decisions) for _ in range(d["k_executed"])],
        "physics/action discrepancy",
    )
    return dict(
        seed=seed,
        method=method,
        attempt=cfg["attempt"],
        version=digest(identity),
        initial=digest(setup),
        actual=realized(commands, [d["action_start"] for d in decisions]),
        success=success,
        transfer=transfer,
        grasp=held,
        actions=n,
        queries=q,
        intervention=interventions[0] if interventions else None,
        opportunities=opportunities,
        wall=runtime["wall_seconds"],
        sim=ticks * setup["dt"],
        latency_ms=[d["inference_ms"] for d in decisions],
        k=[d["k_executed"] for d in decisions],
    )


def wilson(x, n):
    z = 1.959963984540054
    p = x / n
    center = p + z * z / (2 * n)
    radius = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return [max(0, (center - radius) / (1 + z * z / n)), min(1, (center + radius) / (1 + z * z / n))]


def paired(base, candidate, key="success"):
    require(set(base) == set(candidate) and base, "unpaired")
    keys = sorted(base)
    b = [s for s in keys if candidate[s][key] and not base[s][key]]
    c = [s for s in keys if base[s][key] and not candidate[s][key]]
    a = sum(bool(base[s][key] and candidate[s][key]) for s in keys)
    n = len(base)
    m = len(b) + len(c)
    delta = np.array([int(candidate[s][key]) - int(base[s][key]) for s in keys])
    samples = np.random.default_rng(42).choice(delta, size=(10000, n)).mean(1) * 100
    p = min(1, 2 * sum(math.comb(m, i) for i in range(min(len(b), len(c)) + 1)) / 2**m)
    return dict(
        n=n,
        a=a,
        b=len(b),
        c=len(c),
        d=n - a - m,
        rescued=b,
        regressed=c,
        baseline=(a + len(c)) / n,
        candidate=(a + len(b)) / n,
        delta_pp=100 * (len(b) - len(c)) / n,
        wilson_B=wilson(a + len(c), n),
        wilson_C=wilson(a + len(b), n),
        bootstrap95_pp=np.percentile(samples, [2.5, 97.5]).tolist(),
        mcnemar_exact=p,
        no_discordance_not_equivalence=m == 0,
    )


def summarize(plan, roots):
    verify_plan(plan)
    split = plan["protocol"]["split"]
    methods = plan["protocol"]["methods"]
    expected = {(j["method"], j["seed"]): j for j in plan["runs"]}
    chosen = {m: {} for m in methods}
    issues = []
    seen = set()
    for root in sorted(roots):
        try:
            cfg = read(root / "config.json")
            method, s = cfg["method"], cfg["seed"]
            key = method, s, cfg["attempt"]
            if key in seen:
                raise RuntimeError("duplicate attempt " + str(key))
            seen.add(key)
            record = validate(root, plan, expected[method, s])
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            EOFError,
            zipfile.BadZipFile,
            AttributeError,
        ) as exc:
            issues.append([root.name, str(exc)])
            continue
        old = chosen[method].get(s)
        if old:
            issues.append(
                [method, s, "duplicate valid; first retained", max(old["attempt"], record["attempt"])]
            )
            if old["attempt"] < record["attempt"]:
                continue
        chosen[method][s] = record
    versions = {r["version"] for group in chosen.values() for r in group.values()}
    require(len(versions) <= 1, "mixed code or environments")
    for seed in SEEDS[split]:
        require(
            len({g[seed]["initial"] for g in chosen.values() if seed in g}) <= 1,
            f"initial state mismatch seed {seed}",
        )
    missing = [[m, s] for m, s in expected if s not in chosen[m]]
    result = dict(
        split=split,
        detector=protocol_detector(plan["protocol"]),
        missing=missing,
        issues=issues,
        valid=sum(map(len, chosen.values())),
    )
    if missing:
        if split != "H":
            result["success_count_bounds"] = {
                m: [sum(x["success"] for x in g.values()) + i for i in (0, len(SEEDS[split]) - len(g))]
                for m, g in chosen.items()
            }
        return result
    result["pairs"] = {
        m: {key: paired(chosen["F15"], chosen[m], key) for key in ("success", "transfer")}
        for m in methods
        if m != "F15"
    }
    summary = {}
    for m, g in chosen.items():
        vals = list(g.values())
        lat = [t for r in vals for t in r["latency_ms"]]
        total = sum(r["queries"] for r in vals)
        transfers = sum(r["transfer"] for r in vals)
        actual = [r["actual"]["pairs"] for r in vals]
        summary[m] = dict(
            complete_pair_scenes=sum(bool(a) for a in actual),
            observed_scenes=sum(any(t["observed"] for t in a) for a in actual),
            complete_pairs=sum(map(len, actual)),
            observed_pairs=sum(t["observed"] for a in actual for t in a),
            n=len(g),
            grasp=sum(r["grasp"] for r in vals),
            transfer=transfers,
            success=sum(r["success"] for r in vals),
            conditional_success=sum(r["transfer"] and r["success"] for r in vals) / transfers
            if transfers
            else None,
            queries_per_episode=total / len(g),
            per100=100 * total / sum(r["actions"] for r in vals),
            wall_mean_s=sum(r["wall"] for r in vals) / len(g),
            latency_p50_p95_ms=np.percentile(lat, [50, 95]).tolist(),
            k_histogram=np.bincount([k for r in vals for k in r["k"]]).tolist(),
        )
    result.update(summary=summary, selected=chosen)
    base = chosen["F15"]
    result["baseline_opportunities"] = [s for s, r in base.items() if r["opportunities"]]
    result["failure_opportunities"] = [
        s for s, r in base.items() if not r["success"] and r["opportunities"]
    ]
    if split == "D1":

        def rank(m):
            v = summary[m]
            return (-v["success"], -v["transfer"], result["pairs"][m]["success"]["c"], v["per100"])

        best = min(TIMINGS, key=rank)
        distinct = [s for s in base if len({str(chosen[m][s]["intervention"]) for m in TIMINGS}) > 1]
        improved = any(
            summary[m][key] > summary["F15"][key] for m in TIMINGS for key in ("success", "transfer")
        )
        result.update(
            distinct=distinct,
            coincidence=1 - len(distinct) / len(base),
            ranking=sorted(TIMINGS, key=rank),
            candidate=None,
        )
        if improved and distinct and result["failure_opportunities"]:
            draws = [chosen[best][s]["intervention"] for s in SEEDS["D1"]]
            result.update(candidate=best, d1_interventions=draws, schedule=schedule(draws))
    if split == "D2":
        e = summary[plan["protocol"]["freeze"]["candidate"]]
        result["minimum_outcome_gate"] = (e["success"], e["transfer"]) > (
            summary["F15"]["success"],
            summary["F15"]["transfer"],
        )
        result["cost_unmatched"] = abs(summary["M"]["per100"] / e["per100"] - 1) > 0.05
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("run_root", type=Path)
    args = parser.parse_args()
    plan = read(args.plan)
    report = summarize(
        plan, [x for x in (args.run_root / plan["protocol"]["split"]).glob("*/*") if x.is_dir()]
    )
    print(json.dumps(report, indent=2))
    if report["missing"]:
        raise SystemExit(2)

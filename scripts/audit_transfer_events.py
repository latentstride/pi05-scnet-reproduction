"""CPU reconstruction from the actual saved commands and collection manifest."""

import argparse
import csv
import os
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.transfer_events.common import (
    COLLECTION_HASH,
    DASH_HASH,
    FINAL,
    ROOT,
    checked,
    read,
    require,
    save,
    sha,
)

KS = (4, 8, 15, 25)
TRIALS_HASH = "859dfcc9f2cbef0a39522c5ab908ecb68b78a1bc192a31f83e26cb733d33ac36"


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def same(c, u, k, j=0):
    return (c - 1 + j) // k == (u - 1 + j) // k


def reference(q):
    start = int(np.flatnonzero(np.diff(q[:, 13]) < -1e-4)[0]) + 1
    c = start + int(np.flatnonzero(q[start:, 13] <= 1e-4)[0])
    u = c + 1 + int(np.flatnonzero(np.diff(q[c:, 6]) > 1e-4)[0])
    return start, c, u


def proxy(q, closed, release, offset):
    # Appendix C deliberately allows later threshold crossings. This is NOT select_prefix.
    left, r = q[:, 6], q[:, 13]
    found = np.zeros(4, bool)
    for i in range(2, len(q) - 1):
        if not (r[i - 2] > 0.05 >= max(r[i - 1], r[i], left[i])):
            continue
        base = (i - 1 + offset) // 15 * 15 - offset
        full = i >= base + 2 and r[max(base, 0)] > 0.05
        for j in range(i + 1, min(base + 15, len(q) - 2) + 1):
            first = left[j] - left[j - 1]
            rising = left[j + 1] > left[j]
            single = first > 0.05 and rising
            found |= [
                full and left[j] >= 0.15,
                full and single,
                single,
                first > 1e-4 and rising and left[j + 1] - left[j - 1] > 0.05,
            ]
    return same(closed, release, 15, offset), found


def reconstruct(accepted):
    # Rebuild SixPhaseSampler without reading H5 or importing the training stack.
    pool, pools, centres = [], {}, {}
    for x in sorted(accepted, key=lambda a: a["train_episode"]):
        ep, n, e = x["train_episode"], x["frames"] - 1, x["events"]
        centres[ep] = e["right_closed"]
        a, b, c, d, f = (
            e[k] for k in ("left_close", "lift", "right_close", "left_release", "right_release")
        )
        windows = (
            range(a - 8, a - 4),
            range(a - 4, a),
            range(b - 4, b),
            range(c - 8, c - 4),
            [*range(c - 4, c), *range(d - 4, d)],
            range(d, f + 4),
        )
        pools[ep] = [sorted({i for i in w if 0 <= i < n}) for w in windows]
        pool.extend((ep, i) for i in range(n))
    counts = np.zeros((2, 9), int)
    for m in range(1, 8001):
        rng = np.random.default_rng(np.random.SeedSequence([42, m]))
        if m % 5:
            batch = [pool[i] for i in rng.choice(len(pool), 4, replace=False)]
        else:
            batch = []
            for ep in rng.choice(sorted(pools), 4, replace=False):
                choices = pools[ep][(m // 5 - 1) % 6]
                batch.append((ep, choices[rng.integers(len(choices))]))
        for ep, t in batch:
            i = t - centres[ep]
            if 0 <= i < 9:
                counts[int(m % 5 == 0), i] += 1
    return counts


def scan_expert(q):
    """Fixed F15 counter on intact H50 windows, no new output after a hypothetical cut."""
    from experiments.transfer_events.policies import Config
    from experiments.transfer_events.run_episode import Controller

    agent = Controller(Config("F15"))
    result = []
    for base in range(0, len(q) - 50, 15):
        block = q[base + 1 : base + 51]
        decision = agent.choose(q[base], block, 600 - base)
        record = agent.commit(q[base], block[:15], decision, False)
        if record["shadow"] == "opportunity":
            result.append((base + record["c"], base + record["r"]))
    return result


def historical(archive, report):
    table = (
        archive / "01_项目说明与课程汇报/期末报告源文件/data/comparison_30trials.csv"
        if archive
        else None
    )
    raw = read(FINAL / "raw-ten-seed-receipts.json")
    by_key = {}
    report += ["", "历史同口径六组，列为 step、K、seed 范围、抓起、独立接管和官方成功，分母各 5。", ""]
    for node in read(FINAL / "comparison.json")["nodes"]:
        step, k, group = node["step"], node["chunk_length"], node["episodes"]
        require(len(group) == 5, "group size")
        for x in group:
            seed = x["seed"]
            key = step, k, seed
            require(key not in by_key, "duplicate history")
            by_key[key] = x
            require(
                x["queries"] == (x["actions"] + k - 1) // k
                and (x["official_check_success"] or x["actions"] == 600),
                "history length",
            )
            if step == 2000:
                receipt = raw[str(seed)]
                require(
                    all(
                        x[j] == receipt[j]
                        for j in (
                            "actions",
                            "queries",
                            "status",
                            "stop_reason",
                            "grasped",
                            "transferred_to_right",
                        )
                    )
                    and receipt["native_success"]
                    is receipt["native_eval_success"]
                    is x["official_check_success"],
                    "historical mismatch",
                )
        report.append(
            f"- {step} / {k} / {min(x['seed'] for x in group)}–{max(x['seed'] for x in group)} / "
            + " / ".join(
                str(sum(x[j] for x in group))
                for j in ("grasped", "transferred_to_right", "official_check_success")
            )
        )
    require(len(by_key) == 30, "comparison denominator")
    if not table or not table.exists():
        report += ["", "缺少桌面 comparison_30trials.csv，未做跨表比对。"]
        return
    for line in rows(table):
        x = by_key.pop(tuple(int(line[j]) for j in ("step", "chunk_k", "seed")))
        actual = [
            x["actions"],
            x["queries"],
            x["stable_bilateral_max_lift_mm"],
            x["longest_bilateral_s"][0],
            x["longest_right_independent_s"],
            *x["final_target_delta_mm"],
            x["final_right_grip"],
        ]
        expected = [
            float(line[k])
            for k in (
                "actions",
                "queries",
                "stable_max_lift_mm",
                "longest_left_s",
                "longest_right_independent_s",
                "dx_mm",
                "dy_mm",
                "dz_mm",
                "final_right_grip",
            )
        ]
        require(
            np.allclose(actual, expected, atol=1e-9, rtol=0)
            and all(
                str(x[a]) == line[b]
                for a, b in [
                    ("grasped", "grasped"),
                    ("transferred_to_right", "transferred_to_right"),
                    ("official_check_success", "official_success"),
                ]
            ),
            "30 trials mismatch",
        )
    require(not by_key, "missing history")
    report += [
        "",
        f"30/30 与桌面 comparison_30trials.csv 的动作、查询、稳定抬升、持物、三项判定、终点三轴和夹爪吻合。其 SHA-256 为 `{sha(table)}`。十场为其中子集。",
    ]


def audit(out, archive, with_pace=False):
    manifest = checked(FINAL / "collection-manifest.json", COLLECTION_HASH)
    trials = checked(FINAL / "ten-seed-results.csv", TRIALS_HASH)
    accepted = read(manifest)["accepted"]
    require(
        len({x["seed"] for x in accepted}) == 150
        and sorted(x["train_episode"] for x in accepted) == list(range(50, 200)),
        "clean150",
    )
    data = []

    def add(group, ep, n, start, c, u):
        require(0 < start < c < u < n, "event order")
        data.append(
            dict(
                group=group,
                episode=ep,
                frames=n,
                start=start,
                C=c,
                U=u,
                close_span=c - start,
                gap=u - c,
                **{f"K{k}": int(same(c, u, k)) for k in KS},
            )
        )

    for x in accepted:
        e = x["events"]
        add(
            "clean150",
            x["train_episode"],
            x["frames"],
            e["right_close"],
            e["right_closed"],
            e["left_release"],
        )
    dash = (
        archive / "02_百条轨迹与可视化/robotwin100_course/data/dashboard_data.json" if archive else None
    )
    hits = defaultdict(lambda: np.zeros((15, 5), int))
    extra = np.zeros((15, 4), int)
    stress = np.zeros((3, 2), int)
    quality = ROOT / "research/robotwin100_course/data/trajectory_quality.csv"
    available = dash and dash.is_file()
    report = [
        "# 交接指令离线复算",
        "",
        f"NumPy {np.__version__}。索引 0 是初始状态，动作从 1 开始。分块 (t−1+j)//K。行数不换算成秒。",
        "clean150 只读采集清单。旧两组使用 dashboard_data.json 的 state14，左、右夹爪列为 6、13。右爪首次下降超过 1e−4 为 start，随后 ≤1e−4 为 C，之后左爪首次增量 >1e−4 为 U。",
    ]
    if available:
        tr = read(checked(dash, DASH_HASH))["trajectories"]
        ref = {(x["robot"], int(x["episode"])): x for x in rows(quality)}
        require(len(ref) == len(tr) == 100, "quality count")
        aloha = {}
        exact = outside = 0
        for x in tr:
            group, ep = x["robot"], int(x["episode"])
            src = ref.pop((group, ep))
            q = np.asarray(x["state14"], float)
            require(
                len(q) == x["n"] == int(src["frames"])
                and q.shape[1:] == (14,)
                and np.isfinite(q).all()
                and x["source_sha256"] == src["sha256"],
                "trajectory mismatch",
            )
            start, c, u = reference(q)
            add(group, ep, len(q), start, c, u)
            detected = scan_expert(q)
            exact += int(same(c, u, 15) and (c, u) in detected)
            outside += int(not same(c, u, 15) and bool(detected))
            if group == "aloha-agilex":
                aloha[ep] = q
            for j in range(15):
                eligible, f = proxy(q, c, u, j)
                if eligible:
                    hits[group][j] += np.r_[1, f.astype(int)]
                else:
                    extra[j] += f
                if eligible and j == 0:
                    for h, factor in enumerate((1, 2, 3)):
                        a, b, d = np.interp(np.arange(3) / factor, [0, 1, 2], q[u - 1 : u + 2, 6])
                        stress[h] += [b - a > 0.05 and d > b, b - a > 1e-4 and d > b and d - a > 0.05]
        total = sum(hits.values())
        require(
            total[0].tolist() == [48, 26, 46, 48, 48]
            and total.sum(0).tolist() == [600, 400, 500, 600, 600]
            and not extra.any()
            and stress.tolist() == [[48, 48], [0, 48], [0, 48]],
            "appendix C mismatch",
        )
        save(
            out / "coverage.json",
            dict(
                by_offset={g: m.tolist() for g, m in hits.items()},
                extra=extra.tolist(),
                stress=stress.tolist(),
            ),
        )
        report += [
            "",
            "## Aloha 0 的 K15 边界",
            "",
            "行 | 左开度 | 右开度 | 指令图（左／右，按 0.01 取整）",
            "---|---:|---:|---",
        ]
        for i in range(181, 197):
            a, b = aloha[0][i, [6, 13]]
            report.append(f"{i} | {a:.6f} | {b:.6f} | {'▍' * round(a * 100)}／{'▍' * round(b * 100)}")
        report += [
            "",
            "195 已开始释放，196 只供 H50 趋势确认。",
            "",
            "## 附录 C 代理覆盖，仅旧 100 条",
            "",
            "各列依次为机会、旧规则、单行、单行跨块、累计跨块。",
        ]
        report.extend(f"- {g} 固定起点 {m[0].tolist()}" for g, m in hits.items())
        report += [
            f"- 合计 {total[0].tolist()}，枚举 15 种偏移 {total.sum(0).tolist()}，另 900 组多报 {extra.sum(0).tolist()}。",
            f"- 48 处释放局部插值，耗时 ×1/2/3 的单行和累计命中 {stress.tolist()}。",
            "重复偏移不独立。示范指令不能验证接触、真实预测误报或闭环增益。两组均已用于探索。",
        ]
        report += [
            "",
            f"完整选择器按固定 F15 扫描可取满 H50 的示范窗口。48 条同块轨迹中 {exact} 条精确返回 C、U，另 52 条中 {outside} 条触发。没有模拟重查输出，末尾不足 H50 的窗口未补造。",
        ]
        if with_pace:
            from dataclasses import asdict

            import pace.calibration
            import pace.core
            import scipy
            from pace.calibration import calibrate
            from pace.core import PaceConfig

            config = PaceConfig()
            calibration = calibrate(
                [aloha[i] for i in range(50)],
                config=config,
                arms=(slice(0, 6), slice(7, 13)),
                percentile=5,
            )
            save(
                out / "pace15.json",
                dict(
                    core_sha256=sha(Path(pace.core.__file__)),
                    calibration_sha256=sha(Path(pace.calibration.__file__)),
                    scipy=scipy.__version__,
                    source="Aloha 0-49 state14 float64",
                    dashboard=DASH_HASH,
                    config=asdict(config),
                    arms=["0:6", "7:13"],
                    max_horizon=15,
                    **calibration,
                ),
            )
            report += [
                "",
                f"PACE15 备选标定，仅 Aloha 0–49 的 float64 驱动目标，P5 = {calibration['threshold']:.10g}。参数详见 pace15.json，未使用 ARX 验证或测试。",
            ]
    else:
        report += ["", "**缺少 Aloha 50 与旧 ARX 50 的 dashboard_data.json，覆盖和变速未测。**"]
    with (out / "events.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
    report += [
        "",
        "## 分块",
        "",
        "组 | 条数 | 中位数（总行/start/C/U） | K4/8/15/25 同块数",
        "---|---:|---|---",
    ]
    offsets = {}
    for g in sorted({x["group"] for x in data}) + ["全部"]:
        part = [x for x in data if g == "全部" or x["group"] == g]
        offsets[g] = {k: [sum(same(x["C"], x["U"], k, j) for x in part) for j in range(k)] for k in KS}
        report.append(
            f"{g} | {len(part)} | {[st.median(x[i] for x in part) for i in ('frames', 'start', 'C', 'U')]} | {[v[0] for v in offsets[g].values()]}"
        )
    save(out / "offsets.json", offsets)
    require(all(x["close_span"] == 13 and x["gap"] == 9 for x in data), "spans")
    report += [
        "",
        f"{len(data)} 条的 C−start 均为 13，U−C 均为 9。共同遍历 j=0…K−1 的最小、均值、最大同块数如下。",
        "",
    ]
    for k, v in offsets["全部"].items():
        require(sum(v) == len(data) * max(0, k - 9), "phase identity")
        report.append(f"- K{k} 为 {min(v)} / {st.mean(v)} / {max(v)}")
    counts = reconstruct(accepted)
    h = counts.sum(0).tolist()
    require(h == [101, 86, 99, 87, 78, 206, 252, 205, 197], "sampling mismatch")
    report += [
        "",
        "## 起点重建",
        "",
        f"按 sampling_six.py 与 train_ema.py，seed 42，微批 1–8000，每批 4，合计 32000。C 至 C+8 为 {h}。",
        f"全窗口分支 {counts[0].tolist()}，六阶段分支 {counts[1].tolist()}。前五行合计 {sum(h[:5])}，后四行 {sum(h[5:])}，每行均值之比 {sum(h[5:]) * 5 / (4 * sum(h[:5])):.3f}。按清单重建，未读取逐批日志或统计 H50 内全部标签。",
        "",
        "## 历史 Orbax 回执",
        "",
    ]
    history = rows(trials)
    totals = [
        sum(x[key] == "True" for x in history)
        for key in ("grasped", "right_transfer", "official_check_success")
    ]
    require(totals == [10, 8, 7], "historical counts")
    report += [f"历史十场抓起、接管、官方成功依次为 {totals}。接管后终点有符号误差含 seed 3。", ""]
    for axis in "xyz":
        values = [float(x[f"final_d{axis}_mm"]) for x in history if x["right_transfer"] == "True"]
        report.append(
            f"- {axis} (mm) n={len(values)}，负 {sum(v < 0 for v in values)}，正 {sum(v > 0 for v in values)}，均值 {st.mean(values):+.3f}，中位数 {st.median(values):+.3f}"
        )
    historical(archive, report)
    report += ["", "## 输入 SHA-256", ""] + [
        f"- {p.name} `{sha(p)}`" for p in [manifest, trials, quality] + ([dash] if available else [])
    ]
    (out / "cpu_audit.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    if not available:
        raise SystemExit("partial audit only: missing Aloha and old ARX dashboard_data.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=os.getenv("ARCHIVE"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pace", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    audit(args.out, args.archive, args.pace)

# π₀.₅ → ARX-X5 第二阶段开发交接

2026-12-22 · experiment/transfer-events · **T0–T2 本地完成，等待确认。未进入 T3。**

**T2 更新（v1.1.0-rc.2 本地封板）**　[抗噪对照与 T2 本地封板说明](noise_comparison.md) 补齐了全组漏检归因、负例定位安全、C 组消融、独立边界崩溃曲线、短窗口 `Late` 重合统计、跨块驱动目标容差修复（`2e-3` 臂 / `1e-4` 夹爪，`strict` 保持精确）及端到端 `detector` 透传封板检查。下文为原提交 `3229f65` 的首轮记录。旧检测器命名为 strict，新计划默认 stable，三行确认 slow3 单列，`wide` 在全部正式入口拦截。仍止于 T2，未进入 T3。

起点为干净的独立 Worktree。HEAD 与本地 main 当时均为 `a2ee3569d6ef1186cbd26c246dfe1bd5e3df7936`。按桌面项目详细说明与 Orca 交接版 v2.0 核对了本地 GitHub 仓库副本。全程只用本机 CPU 和现有文件。未连接 Colab、启动云端、运行真实仿真、调用模型、使用加速器、挂载 Drive、传输数据、推送或合并。未改桌面材料、原始九脚本快照、research/final_20261126、media/final-arx 或 main。

[可重建离线报告](cpu_audit.md) · [控制与配对协议](protocol.md) · [运行缺口和下次清单](runtime_gaps.md) · [未执行 Notebook](../../notebooks/arx_g4.ipynb)

## T0 核查结果

- 原始历史十场抓起 10、右手独立接管 8、官方成功 7，成功 seed 为 0、1、2、5、7、8、9。30 场对照与课程工程逐项吻合，十场已含在内。均来自历史 Orbax，未做 HF 权重复跑。
- seed 3 已接管 18.448 s，终点 x 约 −35.712 mm，超过单轴容差 5.712 mm。4、6 未形成独立接管，4 终态有支撑，6 终态仍有左手双指接触。需新日志才可定位原因。8 场接管后 x、y 平均偏差 −13.890、+5.787 mm，不作控制补偿。
- 100 条逐行指令加 150 条采集事件均满足闭合跨度 13 行、闭合至释放间隔 9 行。K15 同块 23+25+42=90/250，移起点后为 39–174。相同起点 K4、K8 均为 0，K25 为 110。9 行是示范指令规律，不对应固定物理时间。
- 附录 C 在旧 100 条的 48 个同块机会中依次命中 26、46、48、48。15 个偏移合计 600 个机会，四规则命中 400、500、600、600，剩余 900 组均无多报。完整在线规则另用固定 F15 的专家片段离线检查，48 处均定位到 C、U，另 52 条无触发。旧两组均已看过。新增 150 条无逐行输入，不纳入召回。
- 原速、二倍、三倍耗时插值，单行规则命中 48、0、0，累计规则为 48、48、48。重建 32000 个起点，C 到 C+8 依次为 101、86、99、87、78、206、252、205、197。前五行合计 451，后四行 860，逐行平均比 2.384。没有读当年逐批日志，无法据此证明查询时机的因果效果。

## T1 实现与风险

[实现目录](../../experiments/transfer_events/) 内，observations.py 管理实际执行历史，policies.py 实现 F15/F8、Early/Mid/Late、M 与 PACE15，run_episode.py 提供虚拟循环和新入口。只在 [当前工作版评测器](../../experiments/final_clean150_ema/evaluate_native.py) 增加可选控制器、探测入口、目标初态及日志。保留原生 take_action、重力补偿、成功与终止逻辑。replay_prefix.py 提供合成 A–D 分支。没有接入视觉复核或 RUA。

- Aloha 0 第 181–195 块，c=6、r=15，三种截断为 6、10、11。左爪第 195 行约 0.075377，第 196 行才到 0.150754。第 16 行只确认趋势。合成 c=6、r=12 时为 6、9、8。
- 差分测试以旧循环的独立转写为参照，核对固定 K、查询状态、逐行动作、提前成功、600 行上限与重置。A/C 的尾部、终点和主计数相同，C 额外保存影子输出。B/D 仅更换画面。没有运行真实原生环境。
- 压力测试用 NumPy seed 42，3 个闭合确认时点 × 5 个释放间隔 × 4 个速度 × 6 种情形。真值按预设事件及能否落入 K15 确定。独立测试闭合斜率、跨块、剩余预算、尖峰、重复触发与非法输入。**360 个合成场景中负例 264，误报 0；正例 96，命中 41，漏检 55。** 负例含早放、反弹、不完全闭合、单行尖峰和窗口外释放。

|释放耗时|无噪声命中 / 12|左爪均匀噪声 ±0.0002 命中 / 12|
|---|---:|---:|
|×1|12|1|
|×2|12|2|
|×3|12|2|
|×4|0|0|

最小片段均取 c=3、r=4，行 0–5。右爪为 [1, 0.1, 0, 0, 0, 0]。原速噪声左爪约 [0.000110, 0, 0.000143, 0.000079, 0.075215, 0.150944]，前段误判 early_release。无噪四倍减速左爪 [0, 0, 0, 0, 0.01884425, 0.0376885]，累计不足 0.05。保留交接版阈值，不用测试结果反向调参。未来先在 F15 预测上核查早放、微小波动、状态不一致和错过机会的比例，若修改规则需另记协议。测试通过仅表示实现和既定断言一致。

## T2 统计、计划和模板

- [计划 CLI](../../scripts/plan_transfer_runs.py) 只写待运行清单。H 原始 SHA-256 为 `3e4ddf919a112a072f6180150fbed339549b968be3fd0dc60eee6358ad4ed2af`。新 130 个预览 XY 组合按毫米取整互异，避开 206 个历史编号与预览。未初始化场景。仅保存 L、D1 待运行文件。D2/H 在测试内用合成配置验结构，未选真实候选。
- [回执与配对工具](../../experiments/transfer_events/summarize_pairs.py) 支持旧汇总目录、新回执、首个合规尝试、初态与版本检查、缺失和异常台账。完整合成 D1 50 条可通过，时机重合时不推荐候选。600 行失败有效，伪造第 250 tick 成功可定位冲突。缺场、重复编号、错 seed/方法、混合版本、空日志、坏停因和错误标志均有测试。
- 100 对纯合成表 a/b/c/d=60/12/8/20。B=68%（Wilson 58.34–76.33%），C=72%（62.51–79.86%），净增 4 个百分点（配对 bootstrap −5 至 +13），精确 McNemar p=0.503445。该表只验算统计实现，与 H 无关。
- pilot.py 与 probes.py 由关闭模板调度。00–07 含批准说明、默认关闭、硬件、探测、加载、首场、短批、清理。无自动连接、下载、挂载或续租。只对文件做 JSON、AST 和 nbformat 检查。超时、阶段、归档读回、篡改和断点测试均用假对象及临时目录。手动核实渲染设备和最终释放，模板不能替代计费确认。真实握手、G4 和物理闭环均未测。

## 重跑与交付

仓库外本机输出目录为 `$HOME/transfer-events-cpu.5n1xZBWS`。主文件为 checks.log、runtime.json、L.json、D1.json 和 audit/ 下的 events.csv、coverage.json、offsets.json、pace15.json、cpu_audit.md。events.csv 含表头共 251 行，SHA-256 为 `51552b317d10f70635fe01f93ce44bf57dc707ad46c3268a23b2d3eadf155964`。部署清单摘要见 runtime.json，覆盖新增文件。离线报告和备选标定已与重跑输出逐字节比对。

在分支根目录执行下列轻量命令。使用已有 NumPy 2.3.5 和 SciPy 1.16.3 的 Python 3.13 环境。PY 可改为同版本解释器。未提供桌面源时，审计会输出 clean150 部分并明确非零退出。

```bash
set -eu
export ARCHIVE="$HOME/Desktop/跨本体"
export AUDIT="$ARCHIVE/04_代码仓库与复现检查/pi05-recovery-audit"
export PY=/opt/anaconda3/bin/python
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
export RUN_ROOT="$(mktemp -d "$HOME/transfer-events-cpu.XXXXXXXX")"
git --no-optional-locks status --short --branch
git rev-parse HEAD main
git rev-parse --verify 'a2ee3569d6ef1186cbd26c246dfe1bd5e3df7936^{commit}'
python3 -B scripts/verify_final_archive.py
python3 -B scripts/check_final_ema_static.py
python3 -B -m unittest discover -s tests -p 'test_final_ema_loading.py'
shasum -a 256 "$AUDIT/holdout100.csv"
python3 -B "$AUDIT/validate_holdout.py" --self-test
"$PY" -B scripts/check_transfer_runtime.py > "$RUN_ROOT/runtime.json"
"$PY" -B scripts/plan_transfer_runs.py --out "$RUN_ROOT/L.json"
"$PY" -B scripts/plan_transfer_runs.py --split D1 --out "$RUN_ROOT/D1.json"
export PYTHONPATH="$AUDIT/PACE/pace/src"
"$PY" -B scripts/audit_transfer_events.py --out "$RUN_ROOT/audit" --pace
cmp "$RUN_ROOT/audit/cpu_audit.md" docs/transfer_events/cpu_audit.md
cmp "$RUN_ROOT/audit/pace15.json" experiments/transfer_events/configs/pace15.json
"$PY" -B -m unittest discover -s tests -p 'test_transfer*.py' -v
"$PY" -B -c 'import nbformat; nbformat.validate(nbformat.read("notebooks/arx_g4.ipynb",as_version=4))'
git diff --exit-code a2ee356 -- experiments/final_clean150_ema/snapshot_20261126 research/final_20261126 media/final-arx
```

本次上述检查退出码均为 0。旧静态检查覆盖 11 个脚本并报告缺包。原归档通过，旧加载测试 8/8，原候选校验自测接受 100 个合成回执并按预期拒绝异常和缺失。新增测试 27/27，无跳过。Ruff 检查通过。交接版附录 A、C 亦独立运行通过。原归档脚本输出的 Notebook terminated 指历史关闭记录。

**下一步等待确认。** 最小可选范围为专用 G4 环境探测。若另外批准模型和三场试跑，按 [清单](runtime_gaps.md) 仅做 L/F15 的 0、3、5，遇不一致即暂停。没有新实测成功率，也没有 D1 入选方案。

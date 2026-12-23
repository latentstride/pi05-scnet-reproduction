# 交接时机对照与回执协议

## 控制接口

冻结 clean150 EMA step-2000，使用配套统计、策略 seed 42、10 步去噪、三路 RGB 与原提示。场景 seed 在外层配置。选择器仅接收 14 维驱动目标、H50×14、已执行指令历史、正剩余行数和方法配置。夹爪 6/13 列在 [0,1]。拒绝非法形状、非有限值和越界，异常进入原生错误回执。V、RUA、恢复动作均无入口。

[选择器](../../experiments/transfer_events/policies.py) 使用一基预测行号，0 为当前状态。右侧从 >0.05 到连续两行 ≤0.05 的第二行是 c。跨块 c=1 需已提交的最后两行，末行与当前状态进行连续性校验：`strict` 保持全 14 维精确 `np.array_equal` 以复现旧基线；`stable`/`slow3` 采用分通道容差（臂关节 `0:6, 7:13` 容差 `2e-3` 吸收 mplib TOPP 离散化与 PhysX float32 驱动目标残差，夹爪 `6, 13` 容差 `1e-4` 严于 `0.0005` 噪声带），超出即记录 `state_mismatch` 并保守跳过，L 阶段须统计实际残差分布。已连续近闭时已有观察，不再次触发。左侧在接近闭合至释放前须 ≤0.05。旧版 strict 的当前块到 c 的增量 >1e−4 会按早放处理。c 后的第一次增量 >1e−4 为 r，下一行仍须上升，两行累计 >0.05。首个候选失败后不顺延。有右爪复开、第二次闭合或明显回落时保守回退。只允许 1 ≤ c < r ≤ min(15, remaining)。r=15 只读第 16 行。

新建计划采用 [stable 抗噪规则](noise_comparison.md)，用 0.0005 容差判断首次显著上升、检查跨阈值抖动和累计回落，仍要求两行累计 >0.05。slow3 是可选三行确认消融。`wide` 仅限离线脚本，在 `Config`、`plan`、`run_episode`、`pilot` 正式入口均被拦截。计划、试运行与运行入口使用同一 `--detector`，逐查询核验版本。旧 L/D1 未写版本时按 strict 解释，D2/H 缺版本字段直接拒绝。只改变预测检测，实际执行事件的统计定义保持固定。

|方法|行为|
|---|---|
|F15|前 15 行，上限按剩余预算裁剪。附加只读机会扫描|
|F8|前 8 行，H50 不变|
|Early / Mid / Late|分别用 c、⌊(c+r)/2⌋、max(c,r−4)，无机会用 F15。Late 可早于 Mid|
|M|从 D1 入选方法按计划顺序取得 10 个空值或 [查询序号,k]，用独立 Random(7283) 有放回抽 20 个。只按 D2 序号分配，不补触发|
|PACE15|传完整解码 H50，臂列 0:6 和 7:13。调用外部 select_horizon，max_horizon=15，最后裁剩余预算。缺包直接报错|

[标定文件](../../experiments/transfer_events/configs/pace15.json) 采用 Aloha 0–49 float64 指令，403 个正对比段，默认 Savitzky–Golay 窗 11、三阶、谷间距 10、速度特征 fps=50、P5 阈值 0.01287040273731512。该配置为源端备选，尚未冻结 D2。没有用 clean150 逐行数据或旧 ARX Val/Test 标定。

[新入口](../../experiments/transfer_events/run_episode.py) 通过可选 controller 调用原工作版 evaluate_native.main，沿用重力补偿、qpos/TOPP、原生终止和逐步记录。每次只提交实际下发行，达到边界且场景未终止才记主动截断，旧后缀丢弃，单场至多一次。查询从 0 重置。前缀决策在 decisions.jsonl，包含单调观测时间（秒）、往返毫秒、候选、各时机位置、实际执行长度、触发及 NPZ 摘要。默认旧 CLI 不写该文件。每个场景在独立进程开始。

同前缀 [replay_prefix.py](../../experiments/transfer_events/replay_prefix.py) 只接合成 sink。逐行重放至截断点，比对状态、图像摘要及调用者提供的数值遥测。A 续旧尾，C 隔离调用后续旧尾，B/D 分别用新旧图像配当前状态、相同查询号，比较到旧边界。noise_spec 记录随机源约定，未计算真实 JAX 键。物理重放容差、实际接触、后续完整任务与影子服务隔离仍待单列验证。

## 实验清单

|集合|场景|方法与顺序|计划场次|
|---|---|---|---:|
|L|0、3、5、1、2、4、6、7、8、9|仅 F15，首批三场包含在十场内|10|
|D1|2026122300–2309|F15、F8、Early、Mid、Late，依序循环移位|50|
|D2|2026122310–2329|F15、PACE15、M、冻结 E，循环移位|80|
|H|2026122200–2299|F15 与冻结 E 按原清单交替先行|200|

总计 340 为研究计划。授权和新增实际场次均为 0。预览仅用于查重。生成器永远只写 dry-run，默认 L。D2 和 H 需明确 --split 与 --freeze。冻结文件含 split、frozen=true、candidate、git_sha、environment_sha256 和 plan.freeze_inputs(split, detector) 生成的内容指纹。D2 另需 D1 配对报告中的 d1_interventions 与 schedule。冻结后改变分析代码、策略、标定或部署清单须重新审查。H 源文件仍逐字节验 SHA-256。

D1 依次按官方成功多、接管多、相对 F15 退化少、总查询数/总行数低排序，同分 Early 优先。无可干预失败、没有改善或三个时机完全重合时暂停。D2 仅报告相对 F15 的最低结果条件和 M 的开销匹配。M 与 E 每百行查询率相差超过 E 的 5% 标为未匹配。研究决策还须人工核查错误和 PACE15 的表现。任何统计结果均不授权新任务。

## 回执与统计

未来完整尝试放在 RUN_ROOT/集合/方法/尝试目录。每个目录含 config.json、runtime.json、service/model.json、native/seed-N/ 和原汇总。config 存 protocol、config_sha256、method、seed、正整数 attempt、git_sha、patch_sha256、environment_sha256。runtime 同时记录后三个版本、exit_code 和 wall_seconds。native 目录保留 setup、握手、查询 NPZ、决策、物理 JSONL、视频与 complete。按尝试调用旧 summarize_native.py 后再汇总。下列命令只读取已有尝试。

```bash
"$PY" -B -m experiments.transfer_events.summarize_pairs "$RUN_ROOT/D1.json" "$RUN_ROOT"
```

校验器复算每个前缀及物理接触，逐 tick 对照动作和查询归属，核对首个官方成功 tick、native_success、native_eval_success、official_check_success、停止原因与上限。600 行无成功为有效失败。视频检查文件头与长度，未解码整段。setup 全量摘要严格配对，含目标与相机，目录或非物理标识变化也可能导致拒绝。单独列异常，重复尝试编号拒绝，多个有效尝试保留编号最小者并记重复。缺场退出 2，开发集给计数上下界，H 暂不揭示汇总。已完成的结果仍须复核异常台账。旧历史回执缺新字段，仅用于原归档核验。

逐场按实际下发指令重建 c、r 和中间查询，报告有完整事件对的场景数与事件次数。条件成功率只取已交接子集。主指标以全部计划场景的官方判定为准。配对表依次列共同成功、挽回、退化和共同失败，给出 seed 清单、Wilson 95% 区间、按 seed 配对 bootstrap 10000 次的差值百分位区间（NumPy seed 42）与双侧精确 McNemar。无不一致对时 p=1，区间退化无法证明等效。开发集与接管指标均属探索性。

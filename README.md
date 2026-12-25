# π₀.₅ 跨本体迁移与 ARX-X5 微调

把 PACE 的 π₀.₅ `handover_block` 策略适配到 RoboTwin 2.0 的 ARX-X5 双臂机器人。实验包括 OpenPI/LIBERO 功能复现、冻结 Aloha 策略的 FK/IK 动作映射，以及用 ARX-X5 专家示范微调。下表评测的 EMA2000 模型用 150 条目标本体示范训练，从三路实时仿真图像和机器人状态生成动作。

**项目仍在优化中。** 下表记录同一 EMA2000 检查点在 RoboTwin `handover_block` 单任务上的两次仿真评测。

|阶段评测（seed 0–9）|自主抓起|右手独立持物 ≥0.2 秒|官方任务成功|公开记录|
|---|---:|---:|---:|---|
|11 月原始 EMA2000 评测（Orbax）|10/10|8/10|**7/10**|[实验报告](docs/final_20261126/final_experiment_report.md)、[逐场 CSV](research/final_20261126/ten-seed-results.csv)及下方录像|
|12 月同一 EMA2000 在 Colab A100 复跑（safetensors）|10/10|10/10|**8/10**|[逐场报告](docs/transfer_events/f15_failure_analysis.md)，完整运行产物存于私有归档|

两次评测均使用 H50/K15（一次预测 50 行动作，执行前 15 行后重新观测），以 RoboTwin 的 `env.check_success()` 判定任务成功。复跑沿用同一组 10 个初态，seed 0–4 曾用于开发并参与早停判断。**8/10 是同一模型的固定 K15 基线复跑结果。** 只有 seed 6 从失败变为成功，seed 3 和 4 两次均失败。

右手独立持物要求左手已抓起物块，随后右手双指接触持续至少 0.2 秒，期间无左臂接触或外部支撑。任务成功另由官方谓词判定。 [指标实现](experiments/transfer_events/summarize_pairs.py#L78-L90)

## 当前优化进度

当前围绕**放置偏差与纠偏**、**右手预接近时的碰撞与对准**开展闭环后训练。实验分支已提交难例筛选、物理日志奖励、基线评测、轨迹采样、训练和配对复评脚本。训练后的成功率变化待评测确认，公开仓库暂未发布后训练前后的对照成绩。 [实验分支](https://github.com/latentstride/pi05-scnet-reproduction/tree/experiment/closed-loop-rl/experiments/closed_loop_rl) · [实验计划](https://github.com/latentstride/pi05-scnet-reproduction/blob/experiment/closed-loop-rl/docs/closed_loop_rl/plan_v2.md)

## 个人贡献

- **ARX-X5 数据与训练归档。** 整理 150 条专家示范的采集清单、数据划分和训练集归一化统计，归档数据读取和 EMA 微调脚本。 [采集清单](research/final_20261126/collection-manifest.json) · [归档提交](https://github.com/latentstride/pi05-scnet-reproduction/commit/a1901e2)
- **EMA 推理接入。** 在已有的 Orbax 推理入口上接入 safetensors EMA 分片，校验参数键、形状和类型，再将训练分区加载到 PACE 基座。 [实现提交](https://github.com/latentstride/pi05-scnet-reproduction/commit/a2ee356)
- **仿真评测与失败诊断。** 补充固定 K15 复跑的 Colab 入口和预测诊断脚本，对照保存的预测与物理轨迹，记录 seed 3 的放置偏差与 seed 4 的预接近碰撞。 [诊断脚本](scripts/audit_l_stage_predictions.py) · [失败分析](docs/transfer_events/f15_failure_analysis.md#5-放置偏差预接近碰撞与交接高度)

## 仿真录像

录像来自 11 月原始评测，每行动作采一帧，以 10 fps 播放。物理持物时长按仿真步计。

- [seed 0 完整成功](media/final-arx/ema2000-k15-seed-0-success.mp4)
- [seed 5 完整成功](media/final-arx/ema2000-k15-seed-5-success.mp4)
- [seed 9 完整成功](media/final-arx/ema2000-k15-seed-9-success.mp4)
- [seed 3 完成交接，放置超出容差](media/final-arx/ema2000-k15-seed-3-failure.mp4)

![仿真 seed 0 完成放置后的画面](media/final-arx/ema2000-k15-seed-0-success-final.png)

## 数据、训练与评测

- **数据适配。** 训练集使用 150 条 CuRobo 生成的 ARX-X5 专家轨迹，按六个任务阶段标记。保留原 HDF5 的 Val/Test 划分，归一化的 q01/q99 只用 Train 计算。动作含 12 个臂关节增量和 2 个夹爪绝对目标。
- **微调。** 更新视觉编码器和动作专家，Gemma 2B 语言模型使用 LoRA。使用 OpenPI 的 Flow Matching 损失、80/20 全轨迹窗口与六阶段采样、轻量关节状态扰动、有效 batch size 16 和 EMA 0.99。第 2,000 步在 seed 0–4 达到 3/5 的预设早停条件，随后用相同权重扩测 seed 5–9，结果为 4/5。
- **仿真。** 评测走原生 `env.take_action(..., action_type="qpos")`，保留逐物理步重力补偿与接触，最多执行 600 行动作。策略自主执行全程。专家采集成绩单独统计。
- **训练对照。** 混合 ARX/Aloha LoRA 在 seed 0–4 完整成功 0/5，190 条示范加辅助损失的旧模型在 K4、K15 和 K25 下分别为 0/5、2/5、1/5。旧模型的 K 对照使用同一权重。150 条示范的 EMA2000 方案同时调整了数据、目标函数和训练配置，[报告](docs/final_20261126/final_experiment_report.md#4-评测协议与同口径总表)列有完整条件。
- **失败分析。** A100 复跑的 seed 3 交接完成后沿 X 轴放偏，终点偏差约 −34 mm，超过 30 mm 容差。seed 4 的右手在闭爪前撞歪方块。两处问题分别发生在交接窗口之后和之前，后续实验因此取消了交接窗口内的动态重规划对照。

冻结 Aloha → ARX 的 FK/IK 映射单独开展，详见[失败分析](docs/g2_failure_root_cause_report.md)。早期 OpenPI/LIBERO 的 15/15 来自三个任务各五场的功能验证，详见[复现基线](docs/final_20261126/openpi_libero_baseline_20261106.md)。

## 代码与复核

|目录|内容|
|---|---|
|[`experiments/final_clean150_ema/`](experiments/final_clean150_ema/README.md)|ARX 数据读取、训练、EMA 推理和原生评测|
|[`experiments/transfer_events/`](experiments/transfer_events/)|固定 K15 复跑及交接事件诊断，附 [Colab 运行说明](docs/transfer_events/colab_f15.md)|
|[`docs/final_20261126/`](docs/final_20261126/evidence_index.md)|实验报告、基线和结果索引|
|[`research/final_20261126/`](research/final_20261126/comparison.json)|逐场结果、训练配置、数据划分与归一化统计|
|[`media/final-arx/`](media/final-arx/README.md)|录像、末帧和文件校验清单|

在仓库根目录运行下列命令，可用 CPU 检查 11 月归档的 JSON/CSV、视频元信息和文件 SHA-256。

```bash
python scripts/verify_final_archive.py
```

训练和仿真需要固定版本的 OpenPI/PACE、ARX 运行模块和资产。原训练 HDF5 与 EMA 参数另存于私有备份，PACE 基座需单独获取。推理入口支持原 Orbax checkpoint 和 Hugging Face safetensors EMA 分片，12 月 A100 复跑使用了后者。版本、路径和权重说明见[运行依赖](experiments/final_clean150_ema/README.md)。

其他分析见 [100 条专家轨迹与静态 IK](research/robotwin100_course/README.md)、[梯度与标签冲突](research/step6/lora-mainline-20261123/k4-learning/README.md)和 [G2 冻结策略实验归档](docs/g2_experiment_archive_20261106.md)。

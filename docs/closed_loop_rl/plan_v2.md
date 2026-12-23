# 第二阶段实验设计：物理奖励闭环后训练（`v2.0.0-alpha.1`）

> **分支**：`experiment/closed-loop-rl`（基于 `experiment/transfer-events` 封板提交 `cc9ec7b`）  
> **前置依据**：L 阶段 10 场 F15 实测与物理归因（见 [l_stage_final_attribution.md](../transfer_events/l_stage_final_attribution.md)）已证伪 `[c, r]` 交接重规划假设，并锁定两大真实失败靶心。

---

## 1. 后训练靶心（锚定 L 阶段物理归因）

当前 `π₀.₅ EMA2000` 在 ARX-X5 上 F15 已有 8/10（10/10 抓起与独立交接），剩余失败与贴边风险集中在两类闭环策略短板：

1. **靶心 A — 远端放置系统性 X 欠冲与放偏无恢复（典型：`seed 3`；贴边预警：`seed 5, 6, 9`）**
   - 交接本身完全平稳（`tilt = 3.09°`），但面对 `tgt_x >= 190 mm` 远端目标存在 `-19 ~ -43 mm` 负向 X 欠冲；`seed 3` 在 `dx = -42.6 mm` 放下后缺乏重抓纠偏能力，蹭至 `act 599` 仍差 `4.0 mm` 超限（`dx = -34.0 mm`）。
2. **靶心 B — 预接近阶段右臂未闭爪前碰倒方块（典型：`seed 4`）**
   - 在极端边缘初始位姿下（`seed 4`: `box=(-54.7, 1.6) mm`, `tgt=(229.4, 199.2) mm`），右爪全开（`rd = 0.998`）接近阶段即于 `act 145` 撞歪方块，倾角在闭爪前从 `0.7°` 飙升至 `87.6°–90.0°`，导致横倒方块悬空卡在指间直至超时。

---

## 2. Hard Subset 划分（`experiments/closed_loop_rl/hard_subset.json`）

通过 [hard_seeds.py](../../experiments/closed_loop_rl/hard_seeds.py) 复用 `plan.preview(seed)`（纯 CPU 与实测 `setup.json` 误差 `< 1.5e-6 m`），在独立候选池 `2026122400..2026124399`（2,000 个候选）中确定性筛选 **40 个未见高风险场景**：

- **严格零泄漏**：与 `H`（100 锁定测试集）、`L`（10）、`D1`（10）、`D2`（20）及 `collection-manifest.json`（205）合计 **336 个排除种子**实现 **0 种子 ID 重叠 + 0 个 1 mm 几何签名重叠**。
- **两层风险覆盖（各 20 场）**：
  - `far_placement`（20 场）：`tgt_x >= 0.190 m`，在 `[190, 205)`、`[205, 220)`、`[220, 235)`、`[235, 250]` 四个子区间各均匀分层取 5 场（实际覆盖 `190.1 ~ 249.9 mm`，均值 `220.0 mm`）。
  - `edge_pose`（20 场）：按 `edge_score = 0.50*box_extremity + 0.30*tgt_extremity + 0.20*yaw_extremity` 选出 Top-20 极端 `(init_box, tgt, yaw)` 组合（`edge_score` `0.8050 ~ 0.8698`，均值 `0.8286`）。
- **分层均衡切分（蛇形 ABBA）**：`RL_TRAIN`（20 场 = 10 远端 + 10 边缘）与 `RL_VAL`（20 场 = 10 远端 + 10 边缘），两集 `tgt_x` 均值（`0.1924` vs `0.1895`）与 `edge_score` 均值（`0.6673` vs `0.6943`）高度对齐。
- **清单哈希**：`manifest_sha256 = 68a98bfb157d3e95b2d19cdeb45017f276dfbfec436fe89bd2ad56ab6b033632`。

---

## 3. 物理奖励公式与偏好对构造（`experiments/closed_loop_rl/reward.py`）

单场回执由 `physics.jsonl`、`complete.json`、`setup.json` 计算连续分阶段标量奖励 `R ∈ [0, 10.5]`：

$$
R = R_{\text{grasp}} + R_{\text{approach}} + R_{\text{transfer}} + R_{\text{placement}} + R_{\text{x\_pen}} + R_{\text{success}} + R_{\text{eff}}
$$

- **$R_{\text{grasp}} \in \{0, 1.0\}$**：左手双指抬升离桌 ≥ 30 mm 持续 ≥ 0.2s 记 `1.0`。
- **$R_{\text{approach}} \in [-0.5, 1.0]$**：左手抓起至右爪闭合前（`drive[13] <= 0.05`）的最大倾角 `θ_pre` 超过 `5°` 线性扣分；若触发**预接近碰撞倾倒**（`θ_pre >= 20°` 且相对抓起基线跳变 `>= 15°`），额外扣 `-0.5`。
- **$R_{\text{transfer}} \in [0, 1.5]$**：右手独立接管成功后按接管倾角线性加权（`θ_xfer <= 5°` 得满分 `1.5`，横倒接管如 `seed 4` `78.1°` 得 `0`）。
- **$R_{\text{placement}} \in [0, 2.5]$** + **$R_{\text{x\_pen}} \in [-0.25, 0]$**：接管后平滑塑形 `2.5*(0.55*exp(-xy/30) + 0.25*exp(-|dz|/10) + 0.20*max(0, 1-θ_fin/30))`，并对 `x_undershoot = max(0, -dx) > 15 mm` 施加方向惩罚，直接拉正远端贴边样本。
- **$R_{\text{success}} \in \{0, 4.0\}$** + **$R_{\text{eff}} \in [0, 0.5]$**：官方成功得 `+4.0` 及步数效率加成 `0.5*(1 - actions/600)`。

**L 阶段 10 场实测单调校准结果**：`clean_success`（`9.79–9.90`, 5 场）> `borderline_success`（`9.35–9.57`, `seed 5, 6, 9`）> `far_x_undershoot`（`4.74`, `seed 3`）> `transfer_failure`（`~2.00`）> `pre_approach_collision`（`0.28`, `seed 4`）> `grasp_failure`（`0.00`），无任何倒挂且杜绝“放弃抓取”奖励塌缩。

**偏好对构造（`build_preference_pairs`）**：同场景多采样 rollout 内按 `ΔR >= min_margin`（默认 `0.5`）构造 `(chosen, rejected)`，强制不变量“失败样本绝不优于官方成功样本”，自动标注 `pair_type`（如 `success_over_far_x_undershoot`、`success_over_pre_approach_collision`、`precision_over_borderline_success`），直接服务于后续 RFT（拒绝采样微调）或 DPO-LoRA。

---

## 4. 下一轮 Colab GPU 预算估算与阶段门禁（剩余额度 `173.27 CU`）

按 A100-80GB 实测吞吐（`13.1 CU/hr`，成功场 ~115s / 失败场 ~220s，均耗 ~150s/场 ≈ `0.55 CU/场`）分两步控预算执行：

| 阶段 | 执行内容 | 场次 / 训练步 | 预计耗时 | 预计 CU | 阶段通过门禁 |
|---|---|---:|---:|---:|---|
| **M1 · 基线摸底** | 用当前锁定 EMA2000 跑完 `RL_VAL`（20 场）+ `RL_TRAIN`（20 场）单次基线 F15 | 40 场 | ~95–110 min | **~21–24 CU** | 确认 Hard Subset 失败率显著高于 `L`（预期 ≤70% 成功，且复现 `far_x_undershoot` 与 `pre_approach_collision` 样本数 ≥ 6 场）；若基线已 ≥95%，立即止损停跑 |
| **M2 · 多采样 Rollout 收集** | 在 `RL_TRAIN` 中挑选基线失败或贴边高价值种子（~10–14 个），每种子多采样 K=4–6 次（加轻量初始/扩散噪声）生成正负轨迹与偏好对 | 50–70 场 | ~120–160 min | **~26–35 CU** | 至少产出 ≥ 20 组高间隔（`ΔR >= 1.5`）同场景偏好对，覆盖两类靶心 |
| **M3 · 轻量 RFT / DPO-LoRA + 复测** | 基于现有冻结参数架构仅微调 LoRA / 轻量动作头 + 在 `RL_VAL`（20 场）配对复测 | 训练 ~30 min + 20 场 | ~80 min | **~18 CU** | `RL_VAL` 官方成功率较 M1 基线净提升 **≥ +15 pp**（且 `L` 10 场无退化、`far_x_undershoot` 与 `pre_approach_collision` 同步下降），达标后再决定是否解锁 `H`（100 场）终评 |

- **合计预算上限**：M1–M3 总计约 **65–77 CU**（不到当前余额 `173.27 CU` 的一半），保留 ≥ 90 CU 留给后续迭代或 `H` 终评；每阶段结束后立即断开运行时避免空转。

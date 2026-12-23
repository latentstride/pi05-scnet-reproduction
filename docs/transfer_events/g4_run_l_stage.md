# Colab G4 开跑指南（PROBE + L 阶段 10 场 F15 复现）

> 适用分支：`experiment/transfer-events`（默认检测器 `stable`，`v1.1.0-rc.2` 已封板）。

## 1. 推送当前实验分支（在本机执行）

```bash
cd /Users/chenpengfei/orca/workspaces/pi05-scnet-reproduction/transfer-events
git push -u origin experiment/transfer-events
```

## 2. 在 Colab G4 准备会话与授权文件

在专用 G4 会话中检出 `experiment/transfer-events` 至 `/content/arx/project`（并准备好已锁定的 `PACE`、`Openpi-PACE` 与 `runtime` 目录），将 [pilot.example.json](../../experiments/transfer_events/configs/pilot.example.json) 复制为 `/content/arx/approval.json` 并按实际环境填写基础项：

- 必填运行项：`cu_rate`（实测 CU/小时）、`reserve_s`（如 `300`）、`episode_s`（如 `900`）、`disk_gib`（如 `10`）、`operator`、`dedicated: true`、`sources`、`store`（如 `"/content/arx/store"`）、`run_id`（如 `"g4_l_stage_01"`）、`image`、`PI05_*` / `HF_MODEL` 路径。
- 如需自动拉取缺失的锁定权重（`base_revision` 与 `weights_revision` 已在代码中固定并强制核验 SHA-256），设置 `"auto_fetch_weights": true`、填入 `"base_repo"` 与 `"ema_repo"`，并在会话环境变量中提供 `HF_TOKEN`（私有仓所需；勿写入 Notebook）。
- `git_sha`、`files`、`patch_sha256`、`allocation_start` 留空时会在 01 单元自动按当前仓库精确填充。

## 3. 打开 Notebook 并只改 3 个参数

在 Colab G4 打开 [notebooks/arx_g4.ipynb](../../notebooks/arx_g4.ipynb)，仅在 **01 单元** 修改以下 3 个参数（其余保持默认即可）：

```python
enabled = True
stage = "L"      # 自动串联 PROBE → 权重核验/拉取 → L 阶段全部 10 场 F15 (0,3,5,1,2,4,6,7,8,9) → 自动诊断
max_cu = 30      # 或改为 max_minutes = 180（按本次批复预算填写，另一项自动按 cu_rate 折算）
```

随后按顺序运行 **01 → 02 → 03 → 04 → 05 → 06 → 07**。运行完毕或遇异常直接执行 **07** 停机清理，并手动断开删除 Colab 运行时以停止计费。

## 4. 预期产出报告路径（跑完直接贴回审查）

07 单元会自动调用 `summarize_pairs.py` 与 `scripts/audit_l_stage_predictions.py`，将全部核心报告汇总至 `<store>/<run_id>/reports/`（同时保留在 `/content/arx/runs/<run_id>/<ts>/`）：

- **`<store>/<run_id>/reports/l_stage_diagnostics.md`** — 核销 `v1.1.0-rc.2` 全部 5 项遗留指标的主诊断报告（优先贴回）
- **`<store>/<run_id>/reports/l_stage_summary.json`** — L 阶段 10 场 F15 官方回执校验与统计汇总
- **`<store>/<run_id>/reports/pilot_report.md`** — 硬件、显存峰值、墙钟耗时、CU 估算与历史偏差摘要
- **`<store>/<run_id>/reports/l_stage_diagnostics.json`** — 完整机读诊断指标（含逐场对齐明细）

如需单独离线重算诊断报告，可执行：

```bash
python -B scripts/audit_l_stage_predictions.py /content/arx/runs/<run_id>/<ts> --out <store>/<run_id>/reports
```

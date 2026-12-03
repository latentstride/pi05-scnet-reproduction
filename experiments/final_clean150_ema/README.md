# Final clean150 EMA: inference entry points and experiment snapshot

最终模型：新 150-clean Train、EMA step-2000、H50/K15。原始 seed 0–9 的已归档结果为 10/10 抓起、8/10 独立交接、7/10 RoboTwin 官方成功，详见[最终报告](../../docs/final_20261126/final_experiment_report.md)。

**HF safetensors 加载入口已静态接线，尚未在全新云端环境重跑全套 10-seed。** 新入口的本地语法、导入接线与小型契约测试不能替代真实大权重加载、GPU 推理或物理闭环验收；既有 7/10 成绩来自原 Orbax EMA 实验。

## External dependencies

|组件|固定版本 / 来源|
|---|---|
|OpenPI|commit `f4e52e6de4cc487a11585a3a7414d610b2883dae`|
|PACE 仿真与集成|commit `fd2e624cc19325cc9b20a620c82d51c0d8e25cc1`|
|PACE handover_block 基座|model revision `17ef545270cf26ed81169893b60f845f80ce6557`；HF 备份不含冻结基座|
|RoboTwin|2.0；实际使用上述固定 PACE checkout 内的 `envs/`、task config 与 ARX 资产。未单独记录可替代该环境的上游 RoboTwin commit|
|CuRobo|0.7.8；用于原生专家采集，qpos/TOPP 评测不调用其 Cartesian 规划|
|Warp|1.12.0|
|Python|3.11+（原数据读取代码使用 `zip(..., strict=True)`）|
|数值 / 模型依赖|JAX、Flax NNX、Optax、Orbax、NumPy、safetensors；须与固定 OpenPI 环境兼容|
|仿真 / I/O 依赖|SAPIEN、Mplib/TOPP、PyYAML、imageio/FFmpeg、h5py、openpi-client、websockets|

还需提供原部署环境 `step5-execution-aligned` 中的 `scripts.step5_arx`（NativePolicy/NativeAdapter、读取器与 Session），训练入口另需 `lifecycle.write`。这些外部运行模块和大资产未完整打包；本目录不是一个无外部依赖的一键安装包。不要从已废弃的 G2/K4 控制器导入评测执行逻辑。

## HF safetensors inference

在账号授权下预先下载私有模型备份目录，并另行取得固定 PACE 基座。入口仅读本地文件，不自动下载、不读取或写入 Token。权重目录需包含：

```text
ema.safetensors.index.json
ema-*.safetensors
norm_stats.json
```

`load_ema_partition.py` 使用备份导出时的索引和 `/` 分隔参数名，将 EMA 已训练参数覆盖到同一模型图的可训练分区，冻结参数仍取自 PACE 基座。替换前核对全部参数键、形状、dtype 及分片归属；不能把此分区当作完整模型直接加载。

以下变量须由部署者设置为自己环境中的实际目录：

```bash
export PI05_PROJECT_ROOT=/path/to/project
export PI05_RUNTIME_ROOT=/path/to/runtime-root
export PI05_BASE_PARAMS=/path/to/pace/orbax/params
export PI05_PACE_DIR=/path/to/pinned-pace-checkout

python experiments/final_clean150_ema/serve_ema.py \
  --hf-weights /path/to/downloaded-hf-model \
  --output /path/to/new-run/service
```

默认读取同一 HF 目录的 `norm_stats.json`，可用 `--norm-stats` 显式指定。必须使用该权重配对的统计，不能替换为早期 40-clean 的统计。训练输入 state 与专家 drive target 一致；12 臂关节增量相对同一 state，夹爪为绝对标量 0 闭 / 1 开，输出解码回原生 14 维。未套用冻结 Aloha 的视觉或动作重定向。

## Orbax compatibility

原位置参数调用保持可用：

```bash
python experiments/final_clean150_ema/serve_ema.py \
  "$PI05_PROJECT_ROOT" /path/to/experiment /path/to/new-run/service 2000 \
  --norm-stats /path/to/paired/norm_stats.json
```

也可用 `--orbax-checkpoint /path/to/checkpoints/step-2000` 指定包含 `ema` 分区的 checkpoint。`--base-params` 或 `PI05_BASE_PARAMS` 可显式指定基座 params；未指定时保留原安装校验与缓存布局兼容。服务默认 `127.0.0.1:52060`，可通过 `--host`、`--port` 修改。

## Native evaluation and configurable paths

```bash
python experiments/final_clean150_ema/evaluate_native.py \
  "$PI05_PROJECT_ROOT" /path/to/new-run/native/seed-0 0 \
  --pace-dir "$PI05_PACE_DIR" --chunk-k 15 --max-actions 600
```

采用原生 `env.take_action(..., action_type="qpos")` 与 `env.check_success()`，保留逐物理步重力补偿；无 G2 自定义提前熔断、人工对准或夹爪覆盖。`--runtime-root` / `PI05_RUNTIME_ROOT` 指向外部原生 ARX I/O 模块。输出目录必须是新目录。

训练入口的 `--dataset` / `PI05_DATASET` 指定 H5；`prepare150.py` 的 `--source` / `PI05_SOURCE_H5`、`--dataset` / `PI05_DATASET`、`--collection-manifest` / `PI05_COLLECTION_MANIFEST` 分别指定已有 190-clean 容器、新输出 H5、采集清单。它仅重现原提取流程，不能用 HF 的 Train-only 导出替代含原 Val/Test 的 190-clean 输入。所有位置由参数或环境提供，不依赖旧 Notebook 机器路径。

## Immutable evidence and local checks

[snapshot_20261126/](snapshot_20261126/) 保留原实验 9 个脚本的精确字节，继续匹配原 [source-provenance.json](../../research/final_20261126/source-provenance.json)。父目录是后续工程化入口；实验结果 JSON、CSV、权重身份和原始来源哈希未改写。80/20 采样以实际分支及训练身份为准，快照顶部的旧 half 描述不代表最终比例。

```bash
python scripts/verify_final_archive.py
python scripts/check_final_ema_static.py
python -m unittest discover -s tests -p 'test_final_ema_loading.py'
```

上述检查不启动模型、WebSocket 服务、仿真或云实例。静态检查会列出本机缺失的外部依赖；纯 Python 契约测试使用小型替身验证键/形状/路径检查和两种 CLI 入口，不宣称验证了真实 safetensors/JAX 加载。

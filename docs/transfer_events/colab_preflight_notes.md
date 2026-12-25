# F15 仿真环境预检记录

这是 T2 离线实验结束时记录的环境缺口和三场试跑方案。完整试跑流程参见 [Colab 运行说明](colab_f15.md)，实测结果见 [A100 复跑报告](f15_failure_analysis.md)。

## 输入与环境

- [ ] 记录批准人、专用会话、白名单、最大尝试数、CU/小时、分配起始时间、时长和 CU 硬上限、可用空间、打包停机预留、允许的输入与私有存储。没有费率时先停止。代码内开关不能阻止平台在点击连接时计费。
- [ ] 冻结本分支实际 Git 提交和 check_transfer_runtime.py 生成的 files_for_deployment、patch_sha256。将清单字段映射到批准文件 files，保持仓库中的 Notebook 原样。外部目录须另行审查。核对 PACE fd2e624 与 Openpi-PACE f4e52e6 完整提交，详见 common.IDENTITY。模板只接受已部署的 checkout，不安装依赖或下载材料。
- [ ] 历史 scripts/step5_arx 的 model、adapter、data、serve、train、config 可在桌面归档定位。还需验证传递导入、配置、实际模块来源和 tokenizer 缓存。ARX-X5 的 URDF、配置和网格在审计目录 assets 下，与 PACE 平级。将来在独立部署目录核对 PACE/assets/embodiments/ARX-X5 布局、桌面与任务资产，不改桌面。固定 checkout 的任务上限 800 经原入口取最小值为 600。
- [ ] 本机 Anaconda Python 3.13.9 能定位 NumPy、SciPy、h5py、yaml、imageio、websockets。默认 import 路径未定位 JAX、Flax、Optax、Orbax、safetensors、SAPIEN、Mplib、OpenPI/client、sentencepiece 或独立 FFmpeg 命令。模块可发现性无法证明真实导入和后端兼容。需核对 GPU 插件与驱动、Vulkan、SAPIEN、Mplib、视频编码和服务共存。原生评测不走 CuRobo 专家路径。
- [ ] 仅在通过探测且另获许可后准备基座 revision 17ef545 的 handover_block/params 和 EMA revision 6322237。基座参数 26 项约 12.44 GB，其中本机按长度检查缺 14 项。EMA 52 片约 3.49 GB 全缺。两者共约 15.93 GB，不含环境、缓存、资产、原始日志与打包副本。权重清单取自本地模型元数据、已存小文件及上传清单。未读取缺失的分片。索引与统计摘要已核，统计和仓库 JSON 数值一致。真实加载还须检查分片归属、键、形状、float32 及 872771344 个元素。推理不需要训练 H5。

## 三场试跑的原计划

1. 先运行 PROBE。核对专用 G4 会话，再参照 [配置示例](../../experiments/transfer_events/configs/pilot.example.json) 填写临时批准文件，使用隔离解释器和已审核路径。先查硬件、驱动、内存、CU 起点和磁盘，再独立检查 JAX 小矩阵与真实 L/0 无头渲染。三路 D435 RGB 应为 240×320×3 uint8，核对顺序、画面、实际 NVIDIA 渲染设备、初态、重力、dt、一次原生 qpos/TOPP、物理日志和视频。探测回执不能计入 L。
2. 渲染检查通过后，检查权重、启动单一回环服务，核验真实 WebSocket 元数据。用探测保存的初始帧和 query_index=0 做两次不驱动的冷暖 H50。记录首次编译、延迟、显存、主存与存储。服务打印 ready 不能替代握手。
3. 重建环境后先 F15/0，回执合格且预算许可才按白名单继续 3、5。历史参考为 288 行成功、600 行交接后放置失败、275 行成功。首次差异暂停排查，不按历史成绩筛选尝试。三场最坏合计 1800 行、120 次场内模型查询，另计冷暖探测。其余七场不自动排队。
4. 逐场按完整剩余长场和停机余量复查预算。费率变化手工暂停并分段重算。模板有子进程超时、服务看门计时和异常清理，但无法保证平台中断、长时间文件读写或内核失联时的计费截止。专人核查计费和清理。每次尝试先本地封包，私有存储读回 SHA-256 后再写完成标记。有效失败也跳过，半场从原始初态重新申请尝试。检查 pilot_report.md 和缺失项。手工断开并删除本次专用运行时，核查活动会话及最终 CU。
5. 以各环节的实耗估算费用。时间按准备、编译、各场墙钟、打包、同步与空闲累计。预计 CU 为各费率时间段小时数乘对应费率之和。首次仅用成功与上限场实耗给后续范围，单列缓存、重试、持久化库与释放前空闲。

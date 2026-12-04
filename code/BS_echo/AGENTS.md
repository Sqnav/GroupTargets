# 回波谱处理约定

- 用户要求每帧导出 RD、AE、四维联合线性功率，矩形窗和 Hann 均使用固定形状 `[128,40]`、`[16,16]`、`[128,40,16,16]`。距离、Doppler 和空间 FFT 均使用原生长度。输出包含物理轴、可广播的有效性掩码、窗参数和 1×2 合图。
- 唯一日常入口为 `run_processing.sh`，通过 `code/runtime_resources.py` 启动 CPU FFT，默认 32 个进程，`--workers` 可覆盖。显示进度条，`--resource-plan` 只预览。默认依次执行矩形窗和周期 Hann，分别写入 `results/BS_echo/radar_spectra` 与 `results/BS_echo/radar_spectra_hann`。旧 NPZ 目录与新 HDF5 格式分开。
- 输入是项目根 `data` 的现有混合 IQ。处理仅使用传感器参数、几何、IQ 路径和完整性身份，禁止用真值、阈值候选或目标数量裁剪谱。真实相干性未验证前，多普勒以 Hz 表示。
- 保持分块写入和逐帧提交收据。断点复用须核验来源 IQ 与 HDF5/PNG 哈希。输入或实现变化以及损坏要明确报告。`--overwrite` 只覆盖同格式派生谱结果。
- 不修改原 IQ、RGB、标签和已发布数据的来源记录。代码修改在原文件内完成，验证只在临时位置跑必要小样，全量由用户自行启动。
- 构建器的规划验收参考函数由 `code/dataset_construction` 独立维护，谱处理入口不导入这些函数。

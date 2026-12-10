# 回波谱处理约定

- 用户要求每帧导出 RD、AE、四维联合线性功率，默认只生成矩形窗，使用固定形状 `[128,40]`、`[16,16]`、`[128,40,16,16]`。距离、Doppler 和空间 FFT 均使用原生长度。输出包含物理轴、可广播的有效性掩码、窗参数和 1×2 合图。
- 唯一日常入口为 `run_processing.sh`，通过 `code/runtime_resources.py` 启动 CPU FFT，默认 32 个进程，`--workers` 可覆盖。显示进度条，`--resource-plan` 只预览。用户2026-12-08要求以后不加Hann：默认只执行矩形窗，写入 `results/BS_echo/radar_spectra`；用户随后明确删除全部Hann逻辑：不再支持其它窗参数，专用入口已删除，已有历史产物不改写。旧 NPZ 目录与新 HDF5 格式分开。
- 输入是项目根 `data` 的现有混合 IQ。处理仅使用传感器参数、几何、IQ 路径和完整性身份，禁止用真值、阈值候选或目标数量裁剪谱。真实相干性未验证前，多普勒以 Hz 表示。
- 保持分块写入和逐帧提交收据。断点复用须核验来源 IQ 与 HDF5/PNG 哈希。输入或实现变化以及损坏要明确报告。`--overwrite` 只覆盖同格式派生谱结果。
- 不修改原 IQ、RGB、标签和已发布数据的来源记录。代码修改在原文件内完成，验证只在临时位置跑必要小样，全量由用户自行启动。
- 构建器的规划验收参考函数由 `code/dataset_construction` 独立维护，谱处理入口不导入这些函数。

- 2026-12-09用户新增FFT检测定位：run_processing.sh在谱处理通过后自动调用scripts/fft_detection.py，--spectra-only可只生成谱。基于原生四维功率的局部训练窗减保护窗噪声估计、默认14dB对比门限、24dB峰值动态范围、4D局部极大与周期NMS；最多128个检测是安全上限，不是真值目标数。默认不插值/不零填充，不改变已有谱或IQ，Doppler只报Hz。正前半球位置由r*[sqrt(1-u²-v²),u,v]恢复，保留平面阵列前后模糊说明。
- 2026-12-10 用户要求删除逐帧 predictions/evaluation/receipts，只保留检测可视化。检测输出改为 results/BS_echo/fft_detection/visualizations 下的 PNG，不再写逐帧 JSON、metrics.json 或 status.json。汇总指标只打印终端；PNG 元数据保存该采样帧的来源绑定和评估，用于校验复用，不另建缓存目录。谱处理自己的 HDF5/收据不受影响。自定义谱目录时默认输出其同级 fft_detection，可用 --detection-output 覆盖。
- GT 仅用于内存中的离线评价与绘图；群成员及 included_in_iq 观察机一起进行 5m 门限内最大匹配数/最小距离的一对一分配，分别列 member/observer 召回。Precision/Recall/F1 针对全部真实散射目标，匹配条件下 3D RMSE/MAE/P95 及距离 RMSE，1/3/5m 全 GT 成功率计入漏检；原生角度栅格粗，不能只报匹配 RMSE。噪声对比阈值不宣称标定 Pfa。
- 检测 CPU 多进程总进度，默认 32，可沿用 --workers/--episode/--frame/--start/--count 选择；2026-12-10 用户进一步要求全部数据可视化并汇报全量检测率/RMSE，因此默认 plot_episodes=0、plot_frames=0，0 表示不抽样，每帧输出 1×2 RD 检出点和 3D 预测/GT。--visualize-only 直接使用已有谱，默认同样处理全量；--check-only 检查所需图片并从 PNG 恢复评价。只有显式设置正数绘图上限时才抽样；若统计范围少于所选输入，必须注明样本统计。--detection-config 接受脚本 DEFAULT 同名字段 JSON；参数固定于评估前，不依据 GT 挑峰。SHA 绑定谱、IQ、标签、配置、实现与抽样选项；匹配 PNG 复用、变化须 --overwrite。--resource-plan 不启动检测。本轮用户明确授权代理执行全量可视化并汇报完成结果；原始 IQ、谱和定位模型不改写。
- 用户要求一张全量指标总图：scripts/detection_overview.py 从所有逐帧 PNG 内嵌评价生成 visualizations/FFT_DETECTION_SUMMARY_CN.png。总图包含 GT/FFT 累计数量、TP/FP/FN、Recall/Precision/F1、条件定位误差、逐航迹平均数量、逐帧数量分布及全 GT 成功率。必须区分 FFT/GT 数量比与检测率，标明 5m 一对一匹配和 RMSE 排除漏检。只读已有评价、不重新检峰，不修改 fft_detection.py 导致全部帧缓存失效，不恢复逐帧 JSON 目录。

- 本轮必要验证通过：原生复数单频IQ经生产FFT→检测的距离/方向/频率位置正确；均匀背景拒绝、周期边界峰合并、共享峰不重复计TP、观察机单列、最大匹配数优先分配、真实旧数据单帧shell全链路与只读检查、校验复用及损坏结果拒绝。小样及图仅/tmp，原生格点单帧召回偏低不代表新数据全量结果；未启动全量或训练。

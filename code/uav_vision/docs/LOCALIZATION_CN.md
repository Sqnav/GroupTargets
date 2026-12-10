# 视觉定位与全量处理

唯一入口：`bash code/uav_vision/run_start.sh`。默认依次检查检测器训练、全量 RGB 检测、冻结 ROI 特征与深度头训练、全量二维关联/定位/群状态及图片；完成阶段经校验后跳过。训练使用全部空闲显存严格大于 20 GiB 且项目锁允许的可见 GPU，不限制利用率和卡数。

## 当前训练划分

`configs/dataset_split.json` 固定使用编号前 800 段训练、后 200 段验证：

- train：episode_000001–episode_000800，800 段、13,397 帧。
- validation：episode_000801–episode_001000，200 段、3,223 帧。

无单独 val/TEST 集合。同一条航迹不拆帧。检测器和深度头读取相同清单。原始采集协议及 RGB/IQ 来源记录保持原字节，在核验采集身份后应用视觉训练清单。旧划分训练的权重不能当作新划分模型，旧训练目录保留到 `.workflow/previous_partition/`；原命令启动后自动从原始预训练初始化重新训练。

## 深度头

DINOv3、FPN、RPN、检测 ROI 提取及检测头全部冻结。1024 维 ROI 经 LayerNorm 和 Linear 映射到 256 维，12 维框尺度/射线几何经 MLP 映射到 64 维；拼接后 320→128→2，输出正的射线深度均值 μ 和标准差 σ。

检测框与 GT 框采用 IoU 门限 0.5 的一对一匈牙利匹配。监督为 rho_GT=(p_GT-o)·d，损失是 Huber + 0.1 Gaussian NLL。只用 train 更新深度头；validation 深度 MAE 最低的 checkpoint 保存为 best.pt。完成后生成 validation_predictions.jsonl、metrics.json 和 loss_curves.png，不额外进行 TEST 评估。

## 全量冻结推理

使用最终冻结深度头处理 protocol 中全部 1,000 段、16,620 帧，统一使用一个 checkpoint。p=o+μd 后转到 base_local 坐标系。相同定位 checkpoint 的历史 DEV 不确定性校准可复用；不存在匹配校准时明确标为未校准，不读取验证/测试 GT 自动调参。

推理顺序为检测 → 二维关联 → 单帧定位 → 群状态。二维关联使用框中心、框尺度与历史图像速度进行匈牙利匹配，采用原图像坐标，不使用背景仿射补偿、三维深度或 GT；Track ID 每条 episode 独立初始化。ID 完全确定后才调用深度头，深度无效或突跳不会重分配身份。定位结果保存同一套 track_id、track_uid。三维速度在定位后沿同一 ID 按真实物理时间差计算，首帧、缺少有效历史或低置信关联速度无效。成员群状态与关系图由确定性算法计算，不训练群网络、不读雷达、不用 GT 推理。训练集内的全量预测不能冒充 OOF 或独立泛化精度。

尚只有一次观测、未能估计速度的新轨迹，将中心距离搜索半径临时扩为 2 倍；首次匹配成功后用图像位移建立速度，并恢复原半径。尺度比上限仍为 2.5，保持匈牙利一对一匹配；代价始终用原半径归一化，避免新轨迹因搜索范围变大而获得不合理的低代价。全部判定只使用当前和历史二维观测。

## 保存位置

- localization/training/：当前划分的深度头、特征、日志、validation 评估及 loss 图。
- 四模块 prediction_results/current/predictions/episode_XXXXXX/：检测、定位、统一身份与速度、群状态与关系图。
- localization/visualizations/episode_XXXXXX/：逐目标三维欧氏误差（米），未匹配检测、无效定位、漏检分别标注。
- association/visualizations/episode_XXXXXX/：UAVxxx ID 和关联状态。
- association/association_errors/episode_XXXXXX/：事后 GT 核对的身份切换或连续可见轨迹断裂；首帧、新目标和单纯低置信度不直接算失败。
- group_state/visualizations/episode_XXXXXX/：逐帧 3D 群状态与 GT 对比。橙色表示预测、蓝色表示 GT，包含成员 ID、群中心、2 标准差空间分布椭球、可靠主方向和整体速度；侧栏显示中心/速度/方向误差及三轴 5%–95% 范围。采用 base_local 米制等比例坐标，每条航迹保持相同视角及比例、随群体位置平移视图。速度箭头表示 1 秒位移，首次观测及缺少对应时间历史时明确标为不可用。
- .workflow/frozen_observations/current/：全量冻结观测、断点和完整性校验。
- localization/validation_oof_cache/：历史开发验收记录，默认日常流程不运行 OOF。显式 --phase15 为开发验收模式。

图片使用 24 像素粗体、深色底框、避让和引线，默认 16 个 CPU 渲染线程，--visualization-workers 可调整。GT 只用于监督和事后评价，按一对一 IoU 匹配计算误差，不回传跟踪器。缺图补齐，成功后清理过期图片和空目录。固定 current 覆盖发布，候选结果校验后再替换，支持中断恢复。

群状态 3D 图片在原入口最后自动检查/生成，默认使用 16 个独立 CPU 绘图进程，并显示统一总进度；完整图片跳过、缺图或校验失败时修复，不重新训练或改变定位与群状态预测。


## 多卡执行

检测器和视觉深度主训练使用 DDP。视觉深度 OOF 也按每张 GPU 一个训练进程执行；同一折使用本次分配的全部 GPU，各折依次训练，保持 episode 排除规则和全局 batch 不变。仅主进程打印训练进度并保存权重，校准和预测导出使用冻结模型。只有一张合格卡时自动单卡执行。

公共执行器为 `code/distributed_training.py`。辅助训练对不等长尾批排除填充样本，并保持原有全局损失权重。`code/distributed_training_compat.json` 记录这次执行方式调整的前后源码 SHA；只有精确匹配的代码版本才沿用已有科学配置身份，数据、模型和损失变更仍会触发原校验。

GPU 选择保持不限制利用率、空闲显存严格大于 20 GiB，使用所有符合可见性和项目锁要求的设备。RGB 检测、冻结 ROI 提取属于推理任务，继续按任务多进程并行。启动入口仍为 `code/uav_vision/run_start.sh`。

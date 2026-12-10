# 共享证据与联合定位：E → F

日常入口只完成融合定位：自动准备 σ 校准和共享证据，训练或复用 B1/B2，保存预测与评估后停止。

```bash
bash /data7/ysq/GroupTargets/code/multimodal_fusion/run_queries.sh
```

仍采用 episode 1–800 TRAIN、801–1000 Validation，不增加 TEST。世界模型使用独立入口；H1/H2/H2.5 旧实验代码已移除。旧命令中的 `--no-world-model`、`--no-depth-diagnostics` 仍可接受，作为兼容参数，不再改变执行范围。

## 自动执行顺序

1. 校验当前冻结检测器、视觉深度头、TRAIN 特征和划分。缺少匹配的 σ 校准时，基于缓存 ROI 进行 5 折深度头交叉拟合；只读取 TRAIN，每折默认 50 轮。GT 投影深度只用于监督，汇总折外残差拟合 σ 比例。原视觉权重不更新；这些折模型是校准准备，不是额外的联合定位对照。
2. 将校准证书绑定到输入协议，重新生成或校验 D1、观察机查询、D2 和 Phase E。候选范围变化会使原查询和证据失效。Doppler 未验收时继续全轴搜索，并屏蔽速度条件特征；不监督物理径向速度。
3. 顺序训练 B1、B2，复用 B0 原始视觉位置。已完整且来源/配置/代码一致的模型直接跳过；未完成模型从最近一轮恢复。
4. 保存 TRAIN 运行预测、Validation 预测和三模型对比，更新统一可视化目录后结束。GT 标签与误差仅保存在评价文件，不放入预测文件。

数值前端默认使用 `/opt/anaconda3/bin/python`，训练使用 `/home/ysq/.conda/envs/ysq_eval/bin/python`，分别满足 h5py 与 PyTorch 依赖。可用 `MULTIMODAL_EVIDENCE_PYTHON` 和 `MULTIMODAL_FUSION_PYTHON` 覆盖。训练阶段调用项目统一资源选择器，不限制 GPU 利用率，要求空闲显存严格大于 20 GiB 且项目锁允许。B1/B2 默认使用所有符合条件的 GPU，不固定卡数；`--parallel-mode single` 可显式选择单卡。CPU 证据处理不占用 GPU。训练显示 B1+B2 的总帧进度、loss、Huber、NLL、验证损失、3D RMSE 和 ETA。

## 两个模型

| 模型 | 输入与交互 | 新训练 |
|---|---|---|
| B0 | 已冻结的视觉深度与位置 | 否 |
| B1 | ROI、几何、深度及 σ、LOMO/DMRG、自身候选和雷达证据、相同观察机/背景输入；成员交互只保留自身 | 是 |
| B2 | 与 B1 相同输入，证据节点汇聚访问它的多个成员，再向成员传播；共享证据连接允许跨成员推理 | 是 |

两者默认 hidden=96，均为 318,436 个可训练参数，相同随机种子、优化器和轮数。冻结前端不加入训练优化器。以整个帧为批量单位，成员和证据均有 padding mask，支持成员缺失和无有效证据。

默认五个候选的掩码 softmax 概率为 π；深度为 `sum(π * candidate_depth) + residual`，残差有有限范围以控制初始训练，能够超出离散候选网格。三维位置严格由 `origin + depth * unit_ray` 得到。输出正标准差，融合后的 σ 尚未经独立经验校准，不能直接宣称概率覆盖率。

监督深度为 `(GT_position - ray_origin) dot ray_direction`。默认损失为投影深度 Huber + 0.05 × Gaussian NLL；不以相机—目标欧氏距离替代射线深度，不使用 GT 生成群状态或模型输入。

**数据边界：**当前 TRAIN 使用冻结视觉模型的训练内运行预测。OOF 只用于 σ 比例校准，不是整个视觉链或联合模型输入的 OOF；检测器也曾见过 TRAIN。Validation 仅用于联合模型选择和评价，不能称为最终独立盲测。

## 代码与结果

- `protocol/prepare_sigma.py`：当前版本的 TRAIN OOF 校准准备、折缓存、恢复和证书。
- `shared_evidence/`：只导出一套完整共享证据；成员/候选节点、跨成员共享计数、证据区域、边、观察机/背景及 mask。
- `localization/data.py`：按 detection UID 校验 ROI 对应、来源 SHA，产生独立输入与监督载荷。
- `localization/model.py`、`losses.py`：B1/B2 前向及监督。
- `localization/run.py`、`evaluation.py`：训练、恢复、预测、指标和 episode 配对 Bootstrap。
- `workflow.py`：唯一入口的阶段检查与自动执行。

输出位于 `results/joint_processing/`：

```text
input_protocol/
  manifest.json
  sigma_calibration.json
  train_oof_calibration/      # 当前权重对应的辅助折模型、折外残差及完成校验
radar_queries/               # 校准候选及局部证据
observer_queries/            # 因果导航 CPI 支持
query_diagnostics/           # 仅离线诊断
shared_evidence/             # 一套共享表示，抽样画图
localization/
  B0/                       # Validation 视觉基线预测与指标
  B1/                       # best.pt、last.pt、history.json、loss.png、TRAIN/Validation 预测
  B2/                       # 同上
  metrics.json
  LOCALIZATION_REPORT_CN.md
  complete.json
  training_cache/           # 冻结训练张量分片、缓存来源及运行升级时的原权重备份
visualizations/              # 统一图片目录；index.html 可浏览所有已生成图片
  radar_queries/             # 成员候选、Doppler、条件 RD/AE
  query_diagnostics/         # D2 总体统计图与抽样诊断矩阵
  shared_evidence/           # 证据区域、成员连接与观察机重叠
  localization/              # B0/B1/B2 指标、训练曲线、3D GT 对比和误差时序
  index.html
  summary.json
```

主要指标为三维 RMSE、MAE、P95、全 GT ≤1m 和 ≤3m 成功率。误差统计以匹配成功且有效的目标为分母，全 GT 成功率包含漏检失败。按群规模、可见率分组；B2−B0、B2−B1 的 95% 区间按 episode 配对重采样。每帧仅使用一份矩形窗雷达输入，联合模型仅支持矩形窗。

新任务默认两个模型各训练 50 轮，全局 batch size=256，学习率 3e-4，使用 DDP。配置位于 `configs/training.json`；已有 checkpoint 自动沿用保存的 batch 及轮次计划。`configs/localization.json` 仅保留历史参数参照；旧入口和 `data_parallel` 参数自动转入 DDP。完整结果生成后才可以判断共享证据是否改善精度；工程小样不作为精度结论。

## 可选命令

```bash
# 只从已有结果生成/复用统一图片，不训练或重新计算数值证据
bash code/multimodal_fusion/run_queries.sh --visualize-only

# 只执行原有数值证据流程，不训练
bash code/multimodal_fusion/run_queries.sh --queries-only

# 证据和校准均已完成时，只检查/恢复 B1、B2
bash code/multimodal_fusion/run_queries.sh --train-only

# DDP 默认使用全部合格 GPU；已有训练自动接续原 batch 计划
bash code/multimodal_fusion/run_queries.sh

# 只读校验，缺少产物返回非零，不申请 GPU 或训练
bash code/multimodal_fusion/run_queries.sh --check-only

# 少量帧仅验证证据阶段；不能用零散帧替代训练 episode 划分
bash code/multimodal_fusion/run_queries.sh --queries-only --episode 1 --frame 0 --frame 1
```

图片默认抽取 5 段航迹、每段 3 帧；总体统计图使用完整评价数据。定位图片只展示正式 Validation 结果，其抽样航迹与包含全部 1,000 段的证据图可以不同。`--plot-episodes`、`--plot-frames` 调整抽样数量，`--visualizations-output` 可指定独立图片目录。缺少或正在生成的上游产物会在总览页标明等待，不会触发训练。完整入口在证据阶段及定位完成后更新图片；`--no-visualizations` 或 `--no-plots` 可跳过统一绘图。

定位 3D 图按原评估的二维框 IoU 匹配复现 GT 对应，并核对已保存误差，不通过三维最近邻重新匹配。所有 GT 都显示，未匹配 GT 单独标识；GT 仅用于评价和显示。图片损坏或来源变化时重新绘图，来源一致时直接复用。原阶段已被完成凭证绑定的统计图保留，统一目录只复制这些小图或从数值结果绘图，不复制雷达谱、模型权重或预测数据。

改变已训练模型的来源、训练配置或实现会拒绝错误恢复；需要通过 `--localization-output` 指定新的明确实验目录。常规相同配置重启继续覆盖同一模型目录的 last/best 权重，不创建 run01/run02。

世界模型代码位于 `code/world_model/`，需要另外启动 `bash code/world_model/run_start.sh`，说明见 [WORLD_MODEL_CN.md](../../world_model/docs/WORLD_MODEL_CN.md)。融合入口不调用该模块；已有代码、权重和结果保留。

## 当前代码范围

本目录保留输入校准、成员雷达查询、观察机查询与 D2 分析、共享证据、B1/B2 融合定位、评价与可视化。H1/H2/H2.5 的独立实验实现及其配置已经删除，旧实验参数会在启动时明确报错。

`diagnostics/` 仍为观察机查询、共享证据和离线评价提供数据及几何工具；`frozen_inputs.py` 用于已完成融合结果的来源核验和续跑。它们属于现用流程。

## 训练吞吐与已有权重接续

首次进入训练时，对冻结来源进行一次验证，使用 8 个 CPU 工作进程按 episode 构造 `training_cache/tensors/train/` 与 `validation/`。分片保存为连续 float32/bool 张量，输入、监督标签、身份元数据分开。后续训练与验证直接读取 mmap 张量，不再反复解析原 JSON、解包 NPZ 或重算几何匹配。源绑定变化或分片损坏时只重建相关缓存；不会重新生成 IQ、雷达谱、DINO 特征。

DDP 每张卡启动一个常驻进程，通过路径重新打开已校验的 mmap 分片，不在进程间复制整套训练张量。每批先生成唯一的全局帧顺序，再均匀分给各卡；保持原随机种子顺序，不因卡数改变而重复/遗漏样本。训练、验证均按有效目标数量加权。末批不足卡数时用无效占位参与通信，不计入 loss、指标或进度；整批没有有效监督时不更新 AdamW。

B1+B2 只显示一条总训练进度：总量为两模型全部轮次的 TRAIN+Validation 帧数。恢复时将已完整保存的轮次计入初始进度；旁边显示模型、轮次、阶段、loss/Huber/NLL 和吞吐。指标默认每 20 batch 汇总显示，各卡不单独显示进度条。

默认全局 batch 为 256，指所有卡合计，不是每卡 256。旧任务继续保存的 batch 计划，例如第 1–7 轮 batch 8、第 8–50 轮 batch 64；B1/B2 不改变优化步预算。显式给旧任务传入不同的 `--batch-size` 会拒绝恢复，避免把更改训练预算伪装为单纯运行提速。新实验可用 `--localization-output` 和 `--batch-size` 设置自己的预算。

新的执行代码位于 `training/`，复用 `localization/` 中原有模型、数据几何和评价。模型使用 FP32，密集掩码损失与原 Huber/Gaussian NLL 的数学定义一致；DDP 按全局有效目标数归一化梯度，不能简单平均各卡 loss。不同 GPU 数量和浮点归约顺序可能造成舍入差异。

当前已经启动的旧进程不会自动切换引擎，也不会被本次代码升级停止。下次启动从完整 checkpoint 接续；旧权重、优化器、历史与完成标记先只读验证，原 best.pt 未被新结果超过时保持原字节不变。已完成 B1 可以直接复用；整套结果已完成时直接核验并跳过，不为使用新引擎而重复训练。新运行另记录执行代码 SHA；科学输入、模型、损失或训练预算变化仍会拒绝错误恢复。

GPU 选择规则不变：不限制利用率，空闲显存严格大于 20 GiB，使用全部符合可见性与项目锁约束的设备。`--parallel-mode single` 可显式用单卡；旧参数 `--parallel-mode data_parallel` 会自动转为 DDP，不再启动 DataParallel。运行过程中不编辑其正在校验的执行源文件。

### DDP 短时实测

在 6 张 A100 80GB 上，以 199 段 TRAIN 中的 8,192 帧分别重复两次；正式旧任务同时运行，因此存在资源争用。下表按两次总帧数除以总耗时统计，包含 CPU 拼批、传输、前后向和优化器，未计进程启动、来源核验、checkpoint 保存及最终预测导出。

| 执行方式 | 全局 batch | 帧/秒 |
|---|---:|---:|
| data_parallel | 64 | 900 |
| data_parallel | 256 | 1878 |
| ddp | 64 | 2640 |
| ddp | 128 | 4990 |
| ddp | 256 | 7336 |

相同 batch 64 的 DDP 约为原执行方式的 2.9 倍；完整任务加速比需实际运行确认。新任务采用 batch 256，已有任务保留原 batch 计划。完整测量、环境和执行源码 SHA 见 [training_benchmark.json](training_benchmark.json)。这些仅为运行效率测试，不作为定位精度或收敛性结论。


TRAIN-only σ 校准 OOF 也使用 DDP，各折依次使用全部分配 GPU；保留原先的 episode 划分、全局 batch 512 和损失。旧 `localization.run` 命令自动转到 `training.run`，`data_parallel` 命令参数仅作为 DDP 的兼容别名。精确源码兼容清单位于 `code/distributed_training_compat.json`，数据与权重文件不因此改写。

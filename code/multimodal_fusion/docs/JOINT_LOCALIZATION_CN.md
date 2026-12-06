# 共享证据与联合定位：E → F

唯一日常入口现在自动完成 σ 校准准备、共享证据和两套联合定位模型：

```bash
bash /data7/ysq/GroupTargets/code/multimodal_fusion/run_queries.sh
```

仍采用 episode 1–800 TRAIN、801–1000 Validation，不增加 TEST。Phase G 双层群体世界模型是后续阶段，本轮不启动时序世界模型训练。

## 自动执行顺序

1. 校验当前冻结检测器、视觉深度头、TRAIN 特征和划分。缺少匹配的 σ 校准时，基于缓存 ROI 进行 5 折深度头交叉拟合；只读取 TRAIN，每折默认 50 轮。GT 投影深度只用于监督，汇总折外残差拟合 σ 比例。原视觉权重不更新；这些折模型是校准准备，不是额外的联合定位对照。
2. 将校准证书绑定到输入协议，重新生成或校验 D1、观察机查询、D2 和 Phase E。候选范围变化会使原查询和证据失效。Doppler 未验收时继续全轴搜索，并屏蔽速度条件特征；不监督物理径向速度。
3. 顺序训练 B1、B2，复用 B0 原始视觉位置。已完整且来源/配置/代码一致的模型直接跳过；未完成模型从最近一轮恢复。
4. 保存 TRAIN 运行预测、Validation 预测和三模型对比。GT 标签与误差仅保存在评价文件，不放入预测文件。

数值前端默认使用 `/opt/anaconda3/bin/python`，训练使用 `/home/ysq/.conda/envs/ysq_eval/bin/python`，分别满足 h5py 与 PyTorch 依赖。可用 `MULTIMODAL_EVIDENCE_PYTHON` 和 `MULTIMODAL_FUSION_PYTHON` 覆盖。训练阶段调用项目统一资源选择器，默认 GPU 利用率低于 50%，按空闲显存和指定数量分配；CPU 证据处理不占用 GPU。训练显示总 batch 进度、loss、Huber、NLL、验证损失、3D RMSE 和 ETA。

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
```

主要指标为三维 RMSE、MAE、P95、全 GT ≤1m 和 ≤3m 成功率。误差统计以匹配成功且有效的目标为分母，全 GT 成功率包含漏检失败。按群规模、可见率分组；B2−B0、B2−B1 的 95% 区间按 episode 配对重采样。同一回波的 Hann 和矩形窗不会当成两个独立训练样本，联合模型默认使用 Hann。

默认两个模型各训练 50 轮，batch size=8，学习率 3e-4。配置位于 `configs/localization.json`。完整结果生成后才可以判断共享证据是否改善精度；工程小样不作为精度结论。

## 可选命令

```bash
# 只执行原有数值证据流程，不训练
bash code/multimodal_fusion/run_queries.sh --queries-only

# 证据和校准均已完成时，只检查/恢复 B1、B2
bash code/multimodal_fusion/run_queries.sh --train-only

# 设置联合模型 batch 和自动选择的 GPU 数量
bash code/multimodal_fusion/run_queries.sh --batch-size 8 --gpu-count 2

# 只读校验，缺少产物返回非零，不申请 GPU 或训练
bash code/multimodal_fusion/run_queries.sh --check-only

# 少量帧仅验证证据阶段；不能用零散帧替代训练 episode 划分
bash code/multimodal_fusion/run_queries.sh --queries-only --episode 1 --frame 0 --frame 1
```

改变已训练模型的来源、训练配置或实现会拒绝错误恢复；需要通过 `--localization-output` 指定新的明确实验目录。常规相同配置重启继续覆盖同一模型目录的 last/best 权重，不创建 run01/run02。

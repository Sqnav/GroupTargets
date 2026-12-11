# 无滤波的群体—成员世界模型

当前流程直接使用冻结融合定位的观测，不再运行 IMM、Kalman、位置平滑或世界模型内部的 Hungarian 二次关联。G1 负责整理观测和群状态，G2 学习未来运动；当前定位与未来预测分别保存。

```text
冻结 B2 融合定位：位置、协方差、Track UID、关系上下文
                         ↓
按上游身份对齐历史，保留真实观测和缺失掩码
                         ↓
历史位置差分得到速度、加速度；当前有效成员聚合群状态 / LOMO
                         ↓
过去 10 帧观测 + 有效性 + 身份存活标记 + 真实时间间隔
                         ↓
G2：成员 GRU + LOMO 群运动分支 + 成员关系注意力
                         ↓
未来 5 / 10 帧成员运动、群中心、空间形状及预测不确定性
```

## 启动

```bash
bash /data7/ysq/GroupTargets/code/world_model/run_start.sh
```

同一个入口依次检查并补齐：原始观测与群状态、辅助融合头条件 OOF、G2 训练和评价。已完成且来源一致的阶段跳过。需先完成 `code/multimodal_fusion/run_queries.sh` 的融合定位；不会重新训练视觉模型或改写正式 B2 权重。

沿用前 800 段 TRAIN、后 200 段 Validation，不增加 TEST。观测整理使用 CPU；训练使用资源调度器选择空闲显存严格大于 20 GiB 且项目锁允许的 GPU，不限制利用率和卡数。

- `--check-only`：只读检查，不创建结果或训练。
- `--g1-only`：只整理原始观测、群状态并评价匀速预测基线。
- `--dynamics-only`：准备 G2 的 OOF 依赖并训练/评价 G2。
- `--world-output`、`--learning-output`：指定输出位置。
- `--dynamics-epochs`、`--dynamics-batch-size`、`--dynamics-learning-rate`：修改 G2 训练预算。

## G1：观测组织和群状态

`states.jsonl` 中的有效 `position_3d` 与 `position_covariance` 直接保留上游融合输出。坐标统一为 `base_local`。源 Track UID 决定历史身份；`world_track_id` 只是 episode 内的稳定编号。源 ID 改变时创建另一身份，不通过位置接近擅自合并。

速度由最近两次有效观测的位置差除以真实物理时间差得到；它描述该观测区间的平均速度。加速度用相邻两个速度区间的中点时间差计算，支持不等间隔。第一条观测没有速度，少于三条观测没有加速度；超过配置的差分最大间隔也标记无效。差分可能放大定位噪声，本版不以滤波掩盖这种噪声。

暂时缺失的目标默认保留身份最多 5 秒：`track_alive=true`，但 `observed=false`、`valid=false`，当前位置、速度、加速度及相应协方差为 `null`。最后一次真实观测及其时间放在独立的 `last_observed_*` 字段。重现且源 UID 相同则继续使用稳定编号；缺失期间没有把预测位置写入观测流。

当前群中心、空间散布、主方向、范围和 LOMO 只使用当前有效观测。LOMO 排除被查询成员；不把同伴运动当作该成员的新测量。成员相对位置和相对速度仅在对应量有效时计算。群体空间协方差描述成员的空间分布，成员定位协方差描述位置不确定性，两者分别保存。缺失成员会改变当前可观测群体的范围和中心，不能把它解释成完整群体的精确状态。

位置不确定性来自上游深度标准差和射线：`σ² ddᵀ + σ_perp²(I-ddᵀ)`，横向标准差默认 0.5 m。群中心保留共同相机误差下限。这些是工程不确定性模型，不能宣称已独立校准。

G1 单独导出 `raw_cv_baseline`：从最后真实观测出发，按历史速度和实际经过时间匀速外推；速度无效则保持最后位置。所有外推明确标记 `forecast_only=true`，不会写回当前观测。这个基线只用于判断 G2 的预测是否有增益，不是滤波器。

## G2：缺失感知的分层动态网络

G2 输入 10 帧历史，使用共享成员 GRU、排除自身的 LOMO 群运动分支和关系注意力。输入包含位置、历史差分运动量、协方差、可靠性、观测年龄、物理时间间隔以及 14 维 DMRG 上下文。

- `member_valid` / `observed` 表示该帧是否有有效真实观测。
- `member_alive` 表示身份是否仍处于保留期，与观测有效性分开。
- 缺失位置的数值占位不进入历史编码，不作为测量。
- 预测起点缺失时，从历史窗口中最后一次有效观测初始化；按有效历史运动量和观测年龄推进到起点，只作为预测初值。
- 最近 10 帧没有真实观测的槽不能凭空初始化预测；全 GT 覆盖统计仍保留这些缺失。

预测分支中的时间推进不修改原始观测。新观测到来后，重新从更新的真实历史发起预测，不将此前预测与新观测做 Kalman 更新。

G2 学习群运动残差、成员运动残差和空间形状，按真实 `dt` 逐步积分位置、速度。训练滚动 5 帧，同一模型评价 5 / 10 帧；预测期间只读取过去和自身上一预测，不读取未来观测，不做 teacher forcing。群中心为预测起点固定队列的算术平均，相对位置以此为参考；空间形状和位置—速度预测不确定性分别建模。协方差的前向传播用于表达预测不确定性，不进行测量更新。

默认 hidden dim 64、50 epochs、batch size 16。损失包含位置、速度、群中心/速度、空间形状、成员相对运动、形状一致性、Gaussian NLL 和预测终点误差。Validation 的 5 帧 ADE 选择 checkpoint，10 帧用于更长预测区间评价。GT 只进入独立标签、离线评价和检查图。

## G3-A/B：运动有效性与固定队列

位置、速度、加速度具有独立有效性。LOMO 速度只对速度有效的同伴加权并重新归一化；加速度使用自己的支持集合。共同运动分支额外读取两类有效标记和数量。关系边中的速度差必须两端速度都有效；否则有限性掩码为假，不能将零占位作为真实零速度。成员相对同伴速度同样有独立有效性。显式预测的加速度可供后续滚动使用，但不会倒写为历史观测。

每次预测的队列仅由起点仍存活、且历史窗口内有真实观测的 Track UID 决定。队列在整个 5/10 帧预测内固定；不依赖未来 GT，不预测成员出生。物理中心为算术平均，成员空间协方差为 `Σ(p-c)(p-c)^T / N`。可靠性权重仍用于同伴信息和隐藏特征聚合，不再改变输出物理中心的定义。形状头仍可修正该队列的空间散布，不能与定位不确定性协方差混为一谈。

只有队列内每个成员都有唯一的起点 GT 锚点，且当前未来步均有 GT，才监督群中心、形状和相对量。缺少任一成员的标签时，该步群标签无效；可用成员仍参与个体位置监督。群速度还要求整个队列的速度有效，输出包含 `group.velocity_valid`；未知群速度以及无效相对速度在预测 JSONL 中保存为 null，避免被当成零。

G2 的 Raw CV 对照在序列内用同一队列和算术定义重新聚合，因此其群指标可直接比较。G1 单独输出的当前鲁棒观测状态仍保留原定义；它不作为固定队列群标签。

主报告使用 `cohort_group_center_rmse_m`、`cohort_shape_frobenius_m2`，同时报告 `cohort_group_label_coverage`、`cohort_group_missing_labels`。`anchored_*` 是相同新口径的兼容别名。`full_gt_*` 仅保留为完整场景对照诊断，`full_gt_population_mismatch_points` 明确统计比较两端成员集合不相同的步数。形状误差只在两侧至少两个成员且形状有效时统计，使用单独分母。

本轮仅实现 G3-A/B，没有启动正式重训。关系年龄编码、运动协方差/交叉协方差输入、5/10 帧联合训练与分时域校准留待后续独立验证；没有增加 Transformer、Group Memory 或滤波。新输入维度和群监督定义与旧 G2 不兼容，下次执行原入口时重建序列并从新 G2 初始化训练，旧权重保留在 `learning/previous_checkpoints/`。已验证的视觉、融合和辅助 OOF 产物继续按原来源复用。

## 训练边界和评价

TRAIN 使用冻结视觉前端条件下的融合头 OOF：按 episode 分成 5 折，每个辅助融合头只用其他 TRAIN 航迹训练，再预测本折。它不覆盖正式 B2，也不等于整条视觉链都完成了 OOF。已有辅助折按来源校验复用；需要补齐时由同一入口完成。Validation 使用正式冻结融合模型。

评价比较相同预测起点和相同锚定身份的 Raw CV 与 G2，报告成员 ADE/FDE、群中心 RMSE、空间形状误差和 95% 椭球经验覆盖率。GT 身份仅由预测起点及过去的检测匹配确定，不在未来重配对以降低误差。全 GT 群体指标、未锚定 GT、身份冲突、缺失预测及短航迹窗口分别统计。

G1 的人工缺失检查默认抽取 5 段 Validation，每次屏蔽一个成员连续 3 帧，检查缺失掩码、身份保留和重现；这不是自然遮挡成功率。可视化左侧只画当前真实观测与 GT，右侧画明确标注的 Raw CV 预测与 GT。G2 另画 Raw CV、G2 和 GT 的轨迹对比。

## 输出

默认保存在 `results/joint_processing/world_model/`，按 episode 组织，TRAIN/Validation 放在元数据中。

| 路径 | 内容 |
| --- | --- |
| `predictions/<episode>/states.jsonl` | 真实观测、缺失与存活标记、历史运动量、当前群状态及 LOMO |
| `predictions/<episode>/forecasts.jsonl` | 单独标记的 Raw CV 基线未来预测，不含 GT |
| `predictions/<episode>/evaluation.json` | 基线离线评价、窗口和覆盖统计 |
| `predictions/<episode>/occlusion_states.jsonl` | 少量受控缺失检查的观测流 |
| `visualizations/` | 原始观测、基线预测与 GT 检查图 |
| `metrics.json`、`occlusion_metrics.json` | 基线指标和身份缺失检查结果 |
| `run_config.json`、`complete.json` | 输入契约、配置、来源与产物 SHA、完成标记 |
| `WORLD_MODEL_REPORT_CN.md` | G1 结果与范围说明 |
| `learning/oof_localization/` | G2 使用的辅助融合头 OOF 预测和权重 |
| `learning/sequence_cache/` | 原始观测历史、缺失掩码、独立标签和配对基线 |
| `learning/best.pt`、`last.pt` | 当前 G2 权重和续训状态 |
| `learning/history.json`、`loss.png` | 训练进度与损失曲线 |
| `learning/predictions/`、`visualizations/` | G2 未来预测和检查图 |
| `learning/metrics.json`、`WORLD_DYNAMICS_REPORT_CN.md` | Raw CV / G2 配对评价及报告 |
| `learning/previous_checkpoints/` | 仅在旧 G2 权重契约不兼容时保留旧权重，避免误续训 |

指标 JSON 保留 `G1` 键用于下游兼容，`model_labels.G1` 明确为 `raw_cv_baseline`。G3-A/B 将 G2 schema、序列缓存和 INPUT_CONTRACT 升级到 v3；G1 的 SOURCE_MODE 和当前观测处理保持原定义。旧滤波序列、旧 G2 完成标记及权重不会作为新 G2 的有效输入。重新运行只重建不兼容的世界模型产物；正式视觉和融合结果不被覆盖。

## 代码职责

| 文件 | 职责 |
| --- | --- |
| `scripts/workflow.py` | 顺序检查、续跑和资源调度 |
| `scripts/run_state.py` | 原始观测/群状态导出、基线预测与评价 |
| `scripts/prepare_oof.py` | 准备辅助融合头条件 OOF |
| `scripts/train_dynamics.py` | G2 训练、续跑、预测和评价 |
| `src/data.py` | 读取冻结融合观测和来源校验 |
| `src/tracker.py` | 源身份历史、真实观测差分、缺失生命周期、独立 CV 基线 |
| `src/state.py` | 鲁棒群状态和 LOMO |
| `src/learning/data.py` | 因果观测序列、掩码与独立标签 |
| `src/learning/model.py` | G2 分层动态网络 |
| `src/learning/losses.py` | 固定队列与有效性约束下的训练损失 |
| `src/learning/contracts.py` | 固定成员、物理群矩和运动支持集合的版本定义 |
| `src/evaluation.py`、`src/plotting.py` | 离线评价和可视化 |

没有群体分裂合并模块，没有重新读取四维雷达功率。融合目录中未接入正式流程的 H1/H2/H2.5 旧实验代码已移除。去掉滤波不意味着预测一定更准，需重新训练 G2 后以 Validation 对比评价。


## 多卡训练执行

`run_start.sh` 的辅助融合头 OOF 和 G2 动力学训练均使用 DDP：每张合格 GPU 一个进程，同一折使用全部分配的 GPU，各折依次执行。DDP 保持全局 batch、训练轮数以及当前 G3 定义的全局损失归一化；末批填充不进入损失或指标。仅 rank 0 写 checkpoint 和显示进度，完成后由原流程进行预测导出及评估。G1 的确定性状态计算不使用 DDP。

已有有效 checkpoint 继续校验并复用。此次执行方式调整的精确源码对应关系位于 `code/distributed_training_compat.json`，新增 checkpoint 同时记录执行器 SHA、卡数和对应清单 SHA。多卡浮点归约顺序与旧执行方式可能有舍入差异，不保证后续训练逐位一致。GPU 策略仍是不限制利用率、空闲显存严格大于 20 GiB、使用全部可见且未被项目锁占用的合格设备。

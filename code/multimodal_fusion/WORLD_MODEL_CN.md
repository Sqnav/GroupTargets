# Phase G：群体—成员状态维护与学习型预测

本版包含 G1 确定性状态维护和 G2 轻量级动态预测。沿用前 800 个 episode 为 TRAIN、后 200 个为 Validation，不增加 TEST。G1 不拟合神经参数；G2 学习群体运动、成员相对运动和形状变化，正式泛化指标来自 Validation。

## 启动

仍使用同一个入口：

```bash
bash /data7/ysq/GroupTargets/code/multimodal_fusion/run_queries.sh
```

依次检查并补齐 TRAIN OOF σ 校准、雷达证据、B1/B2 联合定位、G1、辅助融合头条件 OOF、G2。已有完整且来源校验通过的阶段跳过。G1 使用 CPU；需要训练时沿用 GPU 自动选择逻辑，默认利用率低于 50%。

已经有完整 Phase F 预测时，运行世界模型部分：

```bash
bash /data7/ysq/GroupTargets/code/multimodal_fusion/run_queries.sh --world-model-only
```

`--world-model-only --check-only` 只检查，不创建结果、不训练。`--world-output` 可指定世界模型目录；默认采用 B2，显式 `--world-model-variant B1` 可更换冻结来源。没有自动根据验证误差选择来源。`--world-model-only --g1-only` 只执行 G1，`--dynamics-only` 直接准备 G2 依赖并训练 G2。原有 `--queries-only` 和 `--train-only` 保持各自阶段；`--no-world-model` 可在 Phase F 后停止。

## G1 数据流

```text
冻结 Phase F：位置、深度 σ、Track UID
           + 冻结视觉：射线、检测置信度
                         ↓
             按 episode 和真实物理时间读取
                         ↓
             CV / CA / CT 的 IMM 预测
                         ↓
          源身份门控 → 未匹配项 Hungarian
                         ↓
              当前位置观测 Kalman 更新
                         ↓
         鲁棒群状态 + 排除自身的 LOMO 状态
                         ↓
      缺失成员使用有界同伴运动先验并增大协方差
                         ↓
          保存当前状态；复制状态做开放预测
```

G1 不再次读取四维雷达功率、不重新查询雷达、不更新视觉定位和已发布融合网络权重。读取 D1 的 JSON 收据仅为复用冻结射线、身份和来源信息，不打开 HDF5。

## 状态与物理约束

- 成员状态：位置、三维速度、加速度、各自协方差、源 Track UID、持久 `world_track_id`、可靠性、观测/外推标记、CV/CA/CT 权重、相对群中心的位置和速度。
- 群状态：鲁棒中心、整体速度和加速度、空间协方差、主方向与有效性、三轴 5%～95% 范围、中心不确定性、成员数量。
- 空间协方差描述成员散布；中心协方差描述估计不确定性。两者不混用，也不把群体当成刚体。
- 坐标统一为 `base_local`；速度来自多次历史观测及滤波，首次观测明确 `velocity_valid=false`。没有把径向速度当作三维速度。
- CT 是水平面协调转弯，转率只由过去的后验速度估计。模式转移和运动传播使用实际秒数，支持不等间隔。
- 位置观测协方差为 `σ² ddᵀ + σ_perp²(I-ddᵀ)`，横向标准差默认 0.5 m。融合 σ 尚未独立校准，因此这是工程噪声模型，不宣称已校准。
- 群体不确定性采用保守聚合并保留共同相机误差下限，避免把多个相关观测当成完全独立。鲁棒权重和历史耦合仍是近似，经验覆盖率需看实测。
- LOMO 直接排除当前成员。只对缺失成员使用当前已观测同伴的加速度先验，限制修正幅度并增加协方差；不把群中心作为第二份独立测量再融合。
- DMRG 上下文可以随输入携带；本版不训练消息网络，也不宣称已经使用可学习的成员关系预测器。

在线默认缺失超过 5 秒退役；期间保留持久身份。重现后先检查已有源身份和位置创新门限，再对未匹配项作 Hungarian 匹配。源 ID 改变时也可以通过门控匹配恢复同一个世界状态 ID，但不保证遮挡后身份必然正确。

## 预测与评价

前 10 帧作为预热，后续每帧复制当前滤波状态，输出未来 5/10 帧。状态递推不读取未来位置、检测或 GT；未来时间戳只作为查询计划。离开 episode 后的展示预测按最后已观测间隔延伸，不参与 GT 评分。

开放预测不会因超过在线 5 秒保留期而删除起点成员，会继续传播不确定性。5/10 指帧数，不假定就是 5/10 秒。当前数据恰好为 1 秒帧间隔，接口仍按物理时间处理。

Validation 评价固定预测起点的 GT 身份，不在未来重新匹配以降低误差。输出：成员 ADE/FDE、群中心 RMSE、空间协方差 Frobenius 误差、3D 95% 高斯椭球覆盖率。另列缺失锚点、缺失预测、身份冲突及有效窗口数量。短航迹不会被补标签，也不会把不足 10 帧的区间当作 10 帧结果。

默认抽取至多 5 段 Validation 航迹做 3 帧人工观测缺失，检查状态保留和重现 ID；这是受控缺失检查，不代表自然遮挡成功率。另抽取至多 5 段、每段 2 个起点画 3D 图。左图为当前状态与 GT，右图为开放预测实线与 GT 虚线。

## 输出位置

`results/joint_processing/world_model/`：

| 路径 | 内容 |
| --- | --- |
| `predictions/episode_xxxxxx/states.jsonl` | 每帧群体和成员后验状态、源身份、关联事件、LOMO |
| `predictions/episode_xxxxxx/forecasts.jsonl` | 每个预热后起点的未来状态；不含 GT |
| `predictions/episode_xxxxxx/evaluation.json` | 离线指标明细、窗口可用性、缺失统计 |
| `predictions/episode_xxxxxx/occlusion_states.jsonl` | 仅少量选定航迹的人工缺失状态流 |
| `visualizations/episode_xxxxxx/` | 少量 1×2 的 3D 状态及未来预测对比图 |
| `metrics.json` | Validation 的 5/10 帧指标与样本数量 |
| `occlusion_metrics.json` | 连续缺失、状态保留和重现身份记录 |
| `run_config.json` | 配置及冻结输入来源绑定 |
| `complete.json`、各 episode 的 `complete.json` | 文件 SHA 和完成校验，支持断点跳过及缺失修复 |
| `WORLD_MODEL_REPORT_CN.md` | 指标、实现范围、噪声假设和复现信息 |

结果按 episode 存放，TRAIN/Validation 作为元数据保留，不再复制两套航迹目录。默认覆盖同一输出位置的本阶段生成文件，输入来源变化会重算；不会覆盖 Phase F 或视觉结果。

## G2：轻量级分层动态网络

G2 的模型约 12.2 万参数，输入 10 帧因果 G1 状态，使用共享成员 GRU、LOMO 群运动分支和排除自身的关系注意力。输入包括位置、速度、加速度、定位协方差、观测与历史有效性、置信度、真实时间间隔，以及 14 维 DMRG 上下文。

```text
TRAIN：辅助融合头 episode OOF 预测 ─┐
                                 ├→ G1 因果状态与身份 → 10 帧历史
Validation：原冻结融合模型预测 ────┘                         ↓
                                                共享成员 GRU
                                                        ↓
                              LOMO 群运动残差 + 成员关系运动残差
                                                        ↓
                                     真实 dt 逐步积分未来位置和速度
                                                        ↓
                          群中心 / 相对运动 / PSD 形状 / 预测不确定性
```

每步只读取历史或前一步自己的预测，不喂未来 GT，不读取未来观测。训练滚动 5 帧，验证同一模型滚动 5/10 帧。新观测到来后仍由 G1 进行身份关联和滤波；随后从更新后的历史重新发起 G2 预测。不会把 G2 预测当作独立观测再次融合。

群中心和速度由预测成员聚合得到，相对位置/速度与绝对状态保持一致。形状分支使用受限 Cholesky 参数，可缩放和剪切空间分布，并对预测成员的实际散布施加一致性损失。形状协方差和成员定位不确定性分别建模；后者通过位置—速度状态协方差与可学习过程噪声传播，不宣称已校准。

损失包含未来位置、速度、群中心/速度、空间形状、成员相对运动、形状一致性、Gaussian NLL 和预测终点误差。GT 只位于独立标签分支；输入归一化使用固定尺度，不在 Validation 上拟合统计量。Validation 的 5 帧 ADE 选择 checkpoint，10 帧用于长预测评价。

默认训练 50 轮、batch size 16、hidden dim 64，配置在 `configs/world_dynamics.json`。可以使用 `--dynamics-epochs`、`--dynamics-batch-size` 和 `--dynamics-learning-rate` 单独调整 G2，避免修改 Phase F 的设置。

### 为什么第一次启动还要准备 5 折预测

原 Phase F 的 TRAIN 导出属于训练内预测。为避免直接用它训练下游动态网络，首次会按完整 episode 建立 5 个辅助融合头：每折从随机初始化开始，仅用其余 TRAIN episode 拟合，并预测本折全部帧。固定轮数结束后导出；不使用该折标签或 Validation 选择辅助权重。现有主融合模型和视觉模型保持不变。

辅助折默认采用原 Phase F 的训练预算，因此第一次准备比单独训练 G2 更耗时。已有折按 SHA 校验跳过，未完成折从已保存 epoch 恢复。`--fusion-oof-epochs` 可显式改变辅助预算；改变预算会重新准备相应辅助预测。原主模型权重绝不被辅助折覆盖。

这明确是**冻结视觉前端条件下的融合头 OOF**：检测器、视觉深度头、σ 校准和雷达特征仍来自固定上游链路，不等同于完整视觉链 OOF。缓存和报告保存这一限制。只有经校验的条件 OOF 才可进入 G2 的 TRAIN 输入。

### G2 输出

默认保存在 `results/joint_processing/world_model/learning/`，不新增结果顶层目录：

| 路径 | 内容 |
| --- | --- |
| `oof_localization/fold_0/` 等 | 辅助融合头权重、训练进度、本折未参与拟合的完整航迹预测 |
| `sequence_cache/` | 按 episode 缓存历史输入、独立 GT 标签及相同起点的 G1 基线 |
| `best.pt` / `last.pt` | G2 最佳验证权重与断点恢复状态 |
| `history.json` / `loss.png` | 每轮 loss、验证 ADE 及曲线 |
| `predictions/episode_xxxxxx/forecasts.jsonl` | G2 成员和群体未来状态；不含 GT |
| `visualizations/` | 少量 G1、G2、GT 轨迹对比图 |
| `metrics.json` | 相同起点/成员的 5/10 帧 ADE、FDE、群中心、形状及覆盖率比较 |
| `WORLD_DYNAMICS_REPORT_CN.md` | 训练结果、来源限制和复现绑定 |

群状态指标分别报告“起点可匹配成员”和“全部 GT 群体”，并记录缺失锚点及不可评价窗口，避免把漏检成员排除后冒充完整群体精度。短航迹不补 GT。学习型网络的 TRAIN 分数仅作训练诊断。

## 代码划分及后续边界

`world_model/data.py` 校验并读取冻结观测；`motion.py` 实现 IMM；`state.py` 负责群状态和 LOMO；`tracker.py` 负责因果预测、更新和身份；`evaluation.py` 单独处理离线 GT；`plotting.py` 抽样绘图；`run.py` 编排、缓存与报告。参数集中在 `configs/world_model.json`。

`world_model/learning/oof.py` 准备辅助条件 OOF；`data.py` 构造按身份对齐的因果序列；`model.py` 和 `losses.py` 定义 G2；`run.py` 负责训练、续跑、评价和导出。G1 继续提供当前状态更新，G2 提供开放未来预测，两者组成同一个分层世界模型。

目前不建模群体分裂合并，也没有宣称完成整条视觉链的 OOF 或预测不确定性的独立校准。正式预测增益需以全量训练后的 Validation 报告为准，小样运行只用于工程验证。

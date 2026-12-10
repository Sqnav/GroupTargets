# 共享雷达证据与输入验收

唯一入口保持为：

```bash
bash /data7/ysq/GroupTargets/code/multimodal_fusion/run_queries.sh
```

完整入口执行 TRAIN OOF σ 准备和 Phase F 两模型训练评估，保存融合定位结果后停止，详见 [JOINT_LOCALIZATION_CN.md](JOINT_LOCALIZATION_CN.md)。使用 `--queries-only` 可单独执行本页的输入校验 → D1 → 观察机与 D2 → Phase E → 抽样可视化。依赖、配置或实现 SHA 变化时派生产物失效，已完成且校验一致的部分复用。世界模型使用独立入口；H1/H2/H2.5 旧实验代码已移除。

继续采用前 800 段 TRAIN、后 200 段 Validation，不新增 TEST。未匹配 GT 在全 GT 候选覆盖率中计失败；定位误差仅在匹配成功的目标上统计。窗口重叠不是独立回波混叠比例，attention 不是目标归属概率。

## 输入协议及当前限制

`results/joint_processing/input_protocol/manifest.json` 绑定当前视觉模块、深度与检测权重、划分、回波元数据、配置及实现。逐段校验光心 schema、逐帧观察机 RF 位置与相机光心相等，机体位置保留在独立来源字段，不能代替光心。

σ 只允许用与当前模型、检测器和划分兼容的 TRAIN 深度头 OOF 拟合，不使用这 200 段 Validation 拟合。完整融合入口缺少兼容校准时自动准备辅助深度头 OOF；单独证据模式不会启动 OOF 训练，可通过 `--sigma-oof-root DIR` 提供完整兼容导出，缺少兼容来源时保持 `uncalibrated`。缩放只影响雷达候选使用的 σ，不改写视觉输出。模型均值和三维位置不变。这不是整条视觉链或融合训练输入的 OOF。

FFT 符号/单位的解析单频控制和实际混合 IQ 的少量观察机相干性审计分别记录。小样不能替代全体成员物理验收，当前 HDF5 的 Doppler 物理轴仍未认证。继续搜索全部 40 个 Doppler bin；速度条件四维插值无效，Phase E 的候选 Doppler 距离也无效。频谱形状仍可作为实测响应描述。真实导航误差尚未建模，AirSim 报告位姿不代表现实导航精度。

观察机插值在物理轴通过后逐脉冲计算，保存 CPI 均值、最大值、有效比例、逐脉冲功率和有效权重。原 24 维接口中的插值功率定义改为 CPI 有效脉冲均值，元数据明确记录定义；当前未验收时标为无效。

## D2 统计修正

24 维特征使用预声明排序方向；偏移先取绝对值，无法预定义单调关系的特征不强行排序。输出成员内部的有符号 Spearman 和绝对值均值，不根据 Validation 选择有利方向。五点秩相关仅为描述性量。

候选排序与随机参考、候选深度 MAE 与视觉 MAE 采用同一批可比较成员，按整个 episode 配对 Bootstrap（默认固定种子、1000 次）输出区间。不能把一个 episode 内的每个成员/帧视为独立样本。未验证 Doppler 的插值功率不进入默认排名。

## Phase E 输出

`results/joint_processing/shared_evidence/`：

- `rectangular/episode_XXXXXX/`：逐帧 NPZ、来源收据、统计与完成校验。
- `metrics.json`：分训练/验证的矩形窗证据节点数、候选连接数、证据成员度、观察机重叠和未解释比例。
- `SHARED_EVIDENCE_REPORT_CN.md`：统计口径与限制。
- `visualizations/`：默认最多 5 段 × 3 帧的矩形窗结果，图中展示证据区域、候选—证据连接、观察机先验和未解释区域。不是全量画图。

上述为阶段内部产物。日常查看统一使用 `results/joint_processing/visualizations/index.html`，共享证据图位于同目录下的 `shared_evidence/`。启动脚本会从已完成的阶段结果抽样绘图；内部已绑定到完成凭证的图片保留，统一图片目录不复制大型证据数组。

证据节点由既有 HDF5 有效四维区域内的局部峰及邻域构建，保存峰值坐标、均值/最大功率、积分功率、局部背景对比、范围和协方差。一个节点可能受多个成员及相干交叉项影响，不能当作一架 UAV。

Candidate–Evidence 保留全部相交关系，允许多对多。边记录原生网格距离、交集/IoU、形状相似度、实测 Doppler 曲线相似度、观察机重叠，以及预测 LOMO/DMRG 的兼容性。固定核和显式 Null、Observer、Background 节点生成描述性成员上下文与歧义；不做一对一分配，不从混合功率中扣除观察机，不选择最终深度。

当前只导出含 Observer/Background 的一套完整共享表示，不再导出四项固定核对照。全局阈值和 64 节点上限可能丢弃弱响应；丢弃范围、保留功率及上限触发情况必须结合报告解释。

上下文是原始 token 特征的描述性聚合，不应把其中周期坐标槽的线性加权值当作物理平均频率或角度。实际区域距离与局部协方差使用周期差分。

## 复查命令

```bash
# 仅更新观察机和 D2；需要当前 D1 已完成
bash code/multimodal_fusion/run_queries.sh --diagnostics-only

# 仅共享表示；需要当前 D1 和观察机查询已经完成
bash code/multimodal_fusion/run_queries.sh --shared-only

# 完整融合定位流程，但跳过证据阶段绘图
bash code/multimodal_fusion/run_queries.sh --no-visualizations

# 核验来源和产物，不写文件
bash code/multimodal_fusion/run_queries.sh --check-only
```

Phase E 自身不输出修正深度或位置；后续 Phase F 输出保存在独立 localization 目录。新数值需要运行入口生成，旧报告不会因修改代码自动成为新版结果。

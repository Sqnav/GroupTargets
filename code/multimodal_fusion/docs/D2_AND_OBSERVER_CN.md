# D2 查询诊断与观察机条件化四维查询

完整入口已串联后续 Phase F，见 [JOINT_LOCALIZATION_CN.md](JOINT_LOCALIZATION_CN.md)。本页 D2 独立命令保持有效；只跑全部数值证据时使用 `--queries-only`。

## 启动与职责

继续使用唯一入口：

```bash
# 已有 D1 时，只执行观察机查询与 D2（推荐本次使用）
bash /data7/ysq/GroupTargets/code/multimodal_fusion/run_queries.sh --diagnostics-only

# 完整日常流程：输入协议 → D1 → 观察机 + D2 → 共享证据 → 少量诊断图
bash /data7/ysq/GroupTargets/code/multimodal_fusion/run_queries.sh

# 小范围检查，两种窗分别分析
bash /data7/ysq/GroupTargets/code/multimodal_fusion/run_queries.sh \
  --diagnostics-only --episode 1 --episode 801 --diagnostics-workers 4

# 只读校验 D2 与观察机已物化产物
bash /data7/ysq/GroupTargets/code/multimodal_fusion/run_queries.sh --diagnostics-only --check-only
```

`--diagnostics-workers` 默认 8，可按 CPU/I/O 负载调整。`--no-visualizations` 跳过所有绘图；`--no-diagnostics` 保留原 D1 工作流；`--visualize-only` 仍然只画原 D1 抽样图，不会启动 D2。默认已串联 Phase E；`--diagnostics-only` 仅执行本页描述的诊断，`--no-shared-evidence` 可跳过 Phase E。不训练网络或启动 Phase F，详见 [SHARED_EVIDENCE_CN.md](SHARED_EVIDENCE_CN.md)。

D1 全量查询不受绘图抽样参数影响。D2 默认分析现行 TRAIN 800 段和 validation 200 段，按 `code/uav_vision/configs/dataset_split.json` 分组，禁止用 TEST 进行开发。两种窗分别统计，不能把它们视作两份独立观测。

## 模块划分

| 模块 | 功能 |
|---|---|
| `observer/query.py` | 从导航状态预测 CPI 支持窗并实际读取现有四维功率 |
| `diagnostics/inputs.py` | 校验 D1、数据来源与检测 UID，只在 D2 匹配 GT |
| `diagnostics/windows.py` | 物理有效四维 bin 的集合、精确交集/并集和重叠矩阵 |
| `diagnostics/metrics.py` | 五项 D2 指标、同分处理和分组统计 |
| `diagnostics/run.py` | 阶段调度、缓存、输入输出绑定与总进度 |
| `diagnostics/report.py` | 中文报告、CSV、汇总图和少量矩阵图 |
| `diagnostics/vision_geometry.py` | 直接复用视觉侧纯几何文件，避免加载检测器、OpenCV 或 Torch |

## 观察机查询的输入与输出

输入是报告的相机光心位置/姿态、过去帧的物理时间，以及同帧 D1 保存的基站坐标系和雷达配置。速度使用过去导航位置差分，禁止使用未来帧。查询函数不接收成员 GT 或 `observer_reference`。

当前回波散射参考点是光心，因此不再次施加机体到相机的安装平移。姿态用于核验导航参考定义；点散射位置模型不额外引入姿态相关 RCS。导航协方差未提供，原生窗口边距不被宣称为校准不确定性。

速度有效时，使用与现有合成器一致的 `t[p] = p × PRI`，从 CPI 开始时刻预测 40 个脉冲位置：

```text
p(t) = p0 + v * t
r(t) = norm(p(t))
u(t) = p_y(t) / r(t)
v(t) = p_z(t) / r(t)
fD(t) = -2 * dot(p(t), velocity) / (r(t) * wavelength)
```

每个脉冲取原生局部四维窗，再对这些窗取并集形成一个 CPI 支持区域。距离按 IFFT 周期折返并处理边界，空间频率按阵列 FFT 周期处理；平面阵列允许前后模糊。D1 成员候选原有的距离/前半空间有效性策略保持不变。

缺少历史速度时，频率假设为 NaN，搜索全部 Doppler。此时只生成位置支持查询，标记 `cpi_valid=false`，不假设真实速度为零。当前 Doppler 物理轴未验证，即使视觉/导航速度有效也默认搜索全部 40 个频率单元。

新查询直接复用 `RadarVolume` 读取所需 range slab，不重做 FFT，不重新生成 IQ，不运行观察机检测器。对有效 CPI 并集去重后计算 24 维支持特征、40 维 Doppler 曲线与峰值坐标。原有观察机 FFT 检测与物理匹配代码不作修改，也不被新查询替代。

输出到：

```text
results/joint_processing/observer_queries/
  rectangular/episode_XXXXXX/frame_XXXXX.npz
  rectangular/episode_XXXXXX/frame_XXXXX.json
  hann/episode_XXXXXX/frame_XXXXX.npz
  hann/episode_XXXXXX/frame_XXXXX.json
```

NPZ 包括 `core_bin_ids`、`halo_bin_ids`、40 个脉冲的时间/位置/查询坐标、`features[24]`、有效性、Doppler 曲线和峰坐标。bin ID 按 `[range,doppler,u,v]` 的 C 顺序展平，可直接与成员窗口作集合交并比较。

JSON 保存导航来源、CPI 有效性、混叠、近场风险、窗口定义、原 IQ/HDF5 和配置/代码 SHA。`support_certified=false`：原生几何窗不是对真实独立回波支持范围的正式认证，尤其不能忽略近场、旁瓣和运动模型误差。

## 五项 D2 分析

1. **候选覆盖率**：成员检测框复用视觉侧 IoU Hungarian 匹配 GT。用沿射线投影深度 `(p_GT-o)·d`，报告候选区间覆盖、离散候选在 0.5/1/3/5m 内的覆盖、最近候选深度/三维误差以及横向射线误差。分别给出有效匹配分母和全 GT 分母，漏检不能被静默排除。
2. **查询分辨率**：区分原始索引窗和去掉无效 bin 后的实际窗，报告五候选的有效唯一窗数、成对 IoU 和重复分组。相同窗口不代表所有 24 项描述都相同，候选相对峰偏移和插值可能变化，但不会产生新的物理分辨率。
3. **成员间证据冲突**：候选级 `[N,K,N,K]`、成员候选并集级 `[N,N]` 的精确有效-bin IoU。一个区域可以被多个成员共同访问，不做强制一对一分配。
4. **观察机影响**：把成员候选窗与独立导航预测的观察机 CPI 并集比较；另用 `observer_reference` 做离线参考 CPI 窗、导航误差和几何区域召回评价。参考数据不写入观察机查询输入或预测输出。
5. **证据区分能力**：24 维特征报告近/远统计、预声明方向的成员内排序能力，以及成员内 Spearman 有符号和绝对值统计；未定义单调关系的特征不强行排序。默认四种功率/对比度分数报告最近 GT 候选 Top1 信用、同集合均匀基线、期望误差和遗憾；未验证 Doppler 的插值不参与排序。并列时平均计分，不用验证集挑选特征方向。按完整 episode 配对 Bootstrap，报告 Top1−均匀参考与 MAE−视觉的置信区间。

观察机“影响比例”表示潜在支持区域重叠，不能解释为独立观察机能量比例。所有窗口中的功率仍来自混合 IQ，含相干交叉项。当前全 Doppler 搜索的几何重叠也不等于这些频率里都存在可归属的目标回波。

## D2 结果与复现

```text
results/joint_processing/query_diagnostics/
  D2_QUERY_DIAGNOSTICS_CN.md
  metrics.json
  feature_statistics.csv
  coverage.png
  evidence_overlap.png
  candidate_ranking.png
  samples/                         # 最多 10 张矩阵示例
  rectangular/episode_XXXXXX/
    frames.jsonl                   # 仅用于离线分析的 GT 标签和统计
    frame_XXXXX.npz                # 候选/成员/观察机重叠矩阵及误差
    complete.json
  hann/episode_XXXXXX/...
  summary.json
```

根报告绑定当前分析范围。已有逐段分析与观察机查询按 SHA 和输入绑定复用；缺失、损坏或输入改变才补齐。新观察机查询先校验 HDF5 SHA，再读局部功率；复用已物化查询时不重读整个 HDF5。报告文字或样式变化不使数值分析缓存失效。

D2 的 GT 标签仅存在于 `query_diagnostics`，不能作为 Phase E/F 的在线输入。后续共享证据建模应使用 D1 与 `observer_queries` 的无成员 GT 产物。D2 本轮不生成任何修正后的深度、位置或速度。

```bash
/opt/anaconda3/bin/python -B -m unittest discover \
  -s /data7/ysq/GroupTargets/code/multimodal_fusion/tests -v
```

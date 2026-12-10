# 视觉射线与四维联合雷达响应查询

完整入口自动完成 TRAIN OOF σ 准备与 B1/B2 联合定位训练评估，然后停止，见 [JOINT_LOCALIZATION_CN.md](JOINT_LOCALIZATION_CN.md)。仅执行本页的证据流程时增加 `--queries-only`；`--visualize-only`、`--diagnostics-only` 仍保留各自独立作用。世界模型使用独立入口；H1/H2/H2.5 旧实验代码已移除。

此模块实现确定性的雷达证据提取。冻结的视觉与群状态作为输入，不训练网络，不修正既有视觉深度，不选择“最亮候选”作为最终位置，也不改写视觉结果或雷达谱。

现已接入输入协议验收、观察机条件化 CPI 查询、D2 五项诊断和 Phase E 共享证据表示，详见 [D2_AND_OBSERVER_CN.md](D2_AND_OBSERVER_CN.md) 与 [SHARED_EVIDENCE_CN.md](SHARED_EVIDENCE_CN.md)。`--queries-only` 的顺序为输入协议 → D1 → 观察机与 D2 → Phase E → 少量可视化；已有 D1 时可使用 `--diagnostics-only`。

## 启动

```bash
bash /data7/ysq/GroupTargets/code/multimodal_fusion/run_queries.sh --queries-only
```

证据模式先处理/校验所有已发布航迹的矩形窗查询，再抽样绘图：从候选航迹中等间隔选 5 段，每段取首、中、末 3 帧，最多 15 张。查询使用 8 个 CPU 工作进程，绘图使用 4 个 CPU 工作进程；每个进程内部计算线程为 1，两个阶段分别显示总进度。重复运行会校验输入与输出 SHA，复用完整的查询数据与图片，补齐缺失或损坏的产物。绘图抽样范围不改变全量数值查询，也不会使绘图内容相同的已有图片失效。

```bash
# 先检查一段航迹的前两帧；使用矩形窗谱
bash /data7/ysq/GroupTargets/code/multimodal_fusion/run_queries.sh \
  --queries-only --episode 1 --frame 0 --frame 1 --workers 2

# 只检查已有结果，不写文件，缺失或过期时返回非零退出码
bash /data7/ysq/GroupTargets/code/multimodal_fusion/run_queries.sh --queries-only --check-only

# 查询矩形窗版本，限制为前 10 段
bash /data7/ysq/GroupTargets/code/multimodal_fusion/run_queries.sh --queries-only --count 10

# 只绘制已有查询结果，先试第一段的前两帧
bash /data7/ysq/GroupTargets/code/multimodal_fusion/run_queries.sh \
  --visualize-only --episode 1 --frame 0 --frame 1 --plot-workers 2

# 默认固定抽样：5 段 × 每段 3 帧，最多 15 张
bash /data7/ysq/GroupTargets/code/multimodal_fusion/run_queries.sh --visualize-only

# 更小的抽样：2 段 × 每段首末 2 帧，最多 4 张
bash /data7/ysq/GroupTargets/code/multimodal_fusion/run_queries.sh \
  --visualize-only --plot-episodes 2 --plot-frames 2

# 只有显式要求才全量绘图；也可以结合 --episode 限定范围
bash /data7/ysq/GroupTargets/code/multimodal_fusion/run_queries.sh \
  --visualize-only --all-visualizations

# 仅进行 D1 数值查询，不运行 D2 或绘图
bash /data7/ysq/GroupTargets/code/multimodal_fusion/run_queries.sh --no-diagnostics --no-visualizations
```

证据阶段通过 `MULTIMODAL_EVIDENCE_PYTHON` 指定 Python，默认使用具有 h5py、NumPy 和 tqdm 的 `/opt/anaconda3/bin/python`；`MULTIMODAL_FUSION_PYTHON` 指定融合入口和训练解释器。此证据阶段以 HDF5 读取和局部统计为主，无需 GPU。严格 SHA 校验会读取整个 HDF5 文件，但不会将整个四维张量载入内存；计算只读取局部 range/Doppler slab。磁盘繁忙时可降低 `--workers`。

## 代码划分

| 文件 | 职责 |
| --- | --- |
| `run_queries.sh` | 融合定位 shell 入口；`--queries-only` 选择 CPU 证据阶段 |
| `configs/queries.json` | 深度偏移、局部窗口、背景窗口与有效性策略 |
| `scripts/v2g.py` | 校验并连接三个公开视觉模块，按 detection UID 读取成员身份、定位、历史速度、LOMO 与关系上下文 |
| `scripts/geometry.py` | 射线深度候选、基站几何、径向速度及 Doppler 假设 |
| `scripts/radar.py` | 原生 HDF5 接口检查、有效性掩码、局部查询与四维插值 |
| `scripts/query_radar.py` | 调度、输出、断点复用、总进度和完成校验 |
| `plotting/__main__.py` | 串联数值查询和绘图，支持仅绘图、仅查询模式 |
| `plotting/render.py` | 按帧汇总所有成员的诊断图、有效性处理和图片校验复用 |
| `plotting/gallery.py`、`evidence.py`、`localization.py` | 统一图片入口、D2/E 汇总和已完成定位结果绘图，不训练网络 |
| `tests/test_queries.py` | 合成几何/雷达数据与导出流程测试 |
| `tests/test_visualizations.py` | 物理切片、空帧、无效成员、图像复用修复及入口测试 |

## 输入与身份连接

读取 `results/uav_vision` 下：

- `localization/prediction_results/current/predictions/episode_*/frames.jsonl`：射线、深度均值/标准差、有效性、checkpoint SHA。
- `association/prediction_results/current/predictions/episode_*/frames.jsonl`：Track ID、历史三维速度、速度有效性、真实时间间隔与关联置信度。
- `group_state/prediction_results/current/predictions/episode_*/frames.jsonl` 和 `frame_*.npz`：排除自身的 LOMO 状态、14 维关系上下文。

按 episode/frame 和 detection UID 连接，而非关联数组的行号。核对 Track ID、图节点顺序、物理时间、公开模块完成记录、逐段回执和逐帧关系文件 SHA。Track ID 只在本 episode 内唯一；跨 episode 使用 `track_uid`。

雷达输入为 `results/BS_echo/radar_spectra`，必须已有完整 `summary.json`。每帧读取原生 `[128,40,16,16]` joint power、四个物理轴、RD/AE 有效性掩码、窗向量、阵元间距及处理属性，并校验旁边 JSON 回执的 HDF5 SHA、原 IQ SHA、配置指纹和 frame index。

视觉 `base_local` 的原点和坐标基必须与 HDF5 的基站位置、阵列坐标基一致；视觉与雷达的 episode 元数据 SHA 也必须一致。矩形窗谱的原 IQ SHA 和物理坐标轴须通过来源校验。不读取 GT、RGB、原始 IQ 或标注文件，也不读取任何评估报告来生成查询。

LOMO 和关系上下文直接复用现有输出并随查询保存。本阶段它们不参与候选打分，也不重新计算群状态。

## 候选与物理边界

每成员默认五个深度候选：

```text
rho = mu + [-2, -1, 0, 1, 2] * sigma
p = o + rho * d
r = norm(p)
u = p_y / r
v = p_z / r
v_r = dot(p, velocity) / r
f_D = -2 * v_r / wavelength
```

径向速度按每个候选的位置分别计算。深度 rho 是沿相机射线的距离，不是到基站的距离 r。负深度、无效视觉定位、基站后半空间、无效方向余弦以及超出已采样距离区间的候选都会标记为无效；不进行距离折返或无声裁剪。

初帧或缺少历史速度时，频率假设保存为 NaN（JSON 中为 null），搜索全部 40 个 Doppler 单元。有效速度假设超出当前无模糊频率区间也退回全轴搜索，不将其当作已消歧的零速或折返速度。

**当前上游 HDF5 的 `physical_velocity_axis_verified` 为 false。默认采用全 Doppler 搜索，保留视觉速度产生的频率假设，但禁用速度条件插值。** 待上游完成真实相干性/物理速度轴验证才可使用可靠频率匹配。`allow_unverified_doppler_prior` 默认 false；主动启用只是工程假设，不能绕过插值的物理验收门槛。

**当前上游视觉 sigma 标为 uncalibrated。** 本模块使用它生成候选并保留该状态，不将 ±sigma 宣称为已校准的概率覆盖区间，不从 GT 拟合新的校准因子。需要强制校准输入时可将 `require_calibrated_sigma` 设为 true，未满足条件时会停止。若未来重新生成经过校准的上游输出，本模块直接使用其 `depth_std_m`，不会二次缩放。

空间 FFT 与 Doppler FFT 的索引具有周期性，边界窗口与插值按周期展开；距离维不周期展开。保留前半空间限制与 AE 物理有效性 mask，不能凭周期索引把非物理的方向角单元变成有效证据。平面阵列的前后模糊仍然存在。

## 局部证据定义

默认局部窗口半宽为 `[1,1,1,1]` 个 bin，背景外窗半宽为 `[2,2,2,2]`。速度有效且物理轴已验证时，内部窗口通常为 `3×3×3×3`；全 Doppler 搜索时为 `3×40×3×3`。距离边界裁切，物理无效单元排除。

背景是外窗中扣除内窗后的有效单元。全 Doppler 模式下，两者 Doppler 都覆盖 40 个单元，背景来自其余三个维度上的外围。每候选保存 24 个特征；具体顺序和单位也写入 NPZ/JSON：

| 特征 | 定义 |
| --- | --- |
| local max / mean / energy | 内窗有效线性功率的最大值、均值、离散求和；energy 是 power-bin sum，不是焦耳 |
| background median | 外围背景有效功率的中位数 |
| peak contrast | `10 log10((local_max + 1e-30) / (background_median + 1e-30))`；缺少背景或功率全零时无效 |
| valid fraction | 内窗物理有效单元占内窗实际单元的比例 |
| peak fraction / entropy | 峰值占总功率比例、归一化功率分布熵；不改变保存的原始线性功率尺度 |
| centroid offsets ×4 | 功率加权中心相对候选的偏移，单位为 bin；没有频率假设时 Doppler 中心偏移无效 |
| spread ×4 | 功率分布的标准差，单位为 bin；全 Doppler 搜索使用圆统计，均匀分布的圆均值/标准差标为无效 |
| peak offsets ×4 | 局部峰相对候选的距离、频率、u、v 偏移，单位分别为 m、Hz、1、1；没有频率假设时频率偏移无效 |
| interpolated power | 候选处 4D 多线性插值功率；须有可用且在频带内的频率假设，所有正权重角点均有效 |
| interpolation valid weight | 有效插值角点的权重和；小于 1 时不对残缺角点重归一化，不输出有效插值功率 |
| core/background counts | 内窗与背景的有效单元数 |

另存 `[N,5,40]` Doppler profile：每个实际搜索频率单元上，局部 range/u/v 内有效功率的均值；没有搜索或没有有效单元的位置保存 NaN，并附 valid mask。零能量窗口可以具有有效采样支持，但 `peak_valid=false`，不输出虚假的峰位置。

仅局部统计不够区分邻近候选时不会强行给出不同结果。`window_group_ids` 在同一成员内标记相同离散窗口，`distinct_query_windows` 记录不同窗口数；4.684 m / 10 Hz / 0.125 的原生采样不会因五个候选或插值而提高真实物理分辨率。

四维功率来自混合 IQ，允许存在相干交叉项。本模块得到的是成员状态假设受到的共享雷达支持，不是该成员的独立回波功率、关联概率或后验概率。

## 保存结构与接口

```text
results/joint_processing/radar_queries/
  rectangular/episode_XXXXXX/frame_XXXXX.npz
  rectangular/episode_XXXXXX/frame_XXXXX.json
  summary.json
  .queries.lock
results/joint_processing/visualizations/
  radar_queries/rectangular/episode_XXXXXX/frame_XXXXX.png
  radar_queries/rectangular/episode_XXXXXX/frame_XXXXX.json
  radar_queries/summary.json
  query_diagnostics/
  shared_evidence/
  localization/
  index.html
  summary.json
```

一个回波、一个窗版本对应一份 NPZ 数据及一份 JSON 说明。没有复制大型 joint power。NPZ 使用无 pickle 数组：

```text
track_ids                 [N]
track_uids/detection_uids  [N]
candidate_depth_m         [N,5]
candidate_position_3d     [N,5,3]     # base_local
query_r_fD_u_v            [N,5,4]
radial_velocity_m_s       [N,5]
features/feature_valid    [N,5,24]
peak_r_fD_u_v             [N,5,4]
doppler_profile_power     [N,5,40]
doppler_profile_valid     [N,5,40]
candidate_valid           [N,5]
geometry_valid/peak_valid [N,5]
doppler_prior_available   [N,5]
doppler_prior_used        [N,5]
window_group_ids          [N,5]
ray_origin/ray_direction  [N,3]
depth_mean_m/depth_std_m   [N]
velocity                  [N,3]
velocity_valid            [N]
relation_context          [N,14]
relation_context_valid    [N]
range/doppler/u/v_axis    [128]/[40]/[16]/[16]
ae_valid/rd_valid         [16,16]/[128,40]
```

JSON 保存物理时间、身份、LOMO、关系特征名称、坐标变换、checkpoint SHA、sigma 校准状态、各候选无效原因与频率搜索模式、窗口索引、原 IQ SHA、HDF5 SHA、FFT/窗归一化及代码/配置 SHA。NaN 在 JSON 中转为 null；读取 NPZ 时应同时使用 valid mask。

`summary.json` 只描述本次所选范围，带 episode/帧/窗筛选条件；仅跑两帧不会被标记为所有航迹全部完成。运行中、失败、完成分别保存 running/failed/complete 状态。每帧结果独立校验，某帧缺失或损坏可重新生成，无需重算其他有效结果；输出锁避免并发写同一目录。

## 逐帧可视化

统一启动脚本将图片保存到 `results/joint_processing/visualizations/`。`--visualize-only` 会汇总所有已有阶段的图片，尚未完成的阶段标记等待；不会补跑训练或数值查询。以下四列说明对应其中的 `radar_queries/` 图片。

默认仅绘制固定抽样。当前 1,000 段数据对应第 1、250、500、750、1000 段；每段取首、中、末帧，短航迹不重复取样。可用 `--plot-episodes` 和 `--plot-frames` 调整数量。显式 `--episode` 覆盖航迹抽样，显式 `--frame` 覆盖帧抽样；只有 `--all-visualizations` 会取消未显式指定维度的默认抽样限制。这些绘图选项不传入数值查询阶段，不会减少其数据范围。

一个回波、一个窗版本对应一张 PNG，每个成员占一行，按 Track ID 排序。列顺序为：

1. 候选深度与局部最大雷达功率曲线，标出视觉均值、参考 sigma 和不同离散窗口数。
2. 候选深度 × Doppler 响应热图，有可用假设时标出视觉 fD；缺少速度时不在零频位置虚构标记。
3. 名义候选角度窗口内的 RD 条件切片，展示完整频率上下文，并标明查询实际使用的 Doppler 单元数。
4. 名义候选距离窗口、实际 Doppler 搜索窗口内的 AE 条件切片，保留原生 16×16 网格与物理 mask。

名义候选取 sigma 偏移最接近 0 的一项；它无效时切片面板说明原因。空帧仍保存一张有明确说明的图。RD/AE 来自同一 joint power 的条件求和，不能将两幅投影里的峰分别当成已关联的成员目标。

显示时各面板以自身最大正功率为 0 dB，动态范围为 40 dB；输入 HDF5 和输出 NPZ 的线性功率均保持原值。全零或全无效功率不会被画成有效峰。图中保留 sigma 和 Doppler 物理轴的验证状态。

图片旁的 JSON 绑定原查询、HDF5 和绘图代码 SHA，记录行内成员身份及切片状态。重复运行会校验并复用图片；`--check-only` 同时检查数值和图片，配合 `--visualize-only` 可只检查绘图产物。绘图单独的完成记录只描述本次绘图范围，不覆盖根目录的数值查询完成记录。

## 测试

```bash
/opt/anaconda3/bin/python -B -m unittest discover \
  -s /data7/ysq/GroupTargets/code/multimodal_fusion/tests -v
```

测试使用临时合成 HDF5 和公开 V2G 契约，覆盖射线/基站距离区别、Doppler 符号、候选径向速度、未知速度、掩码、频率/空间周期边界、16 角点插值、损坏输入、身份连接、空帧和无效定位、断点复用/损坏修复及跨窗 IQ 一致性。

HDF5 的局部读取依据 h5py 的 [Dataset slicing / hyperslab 接口](https://docs.h5py.org/en/stable/high/dataset.html#reading-writing-data)。本模块没有改变现有 FFT 处理与数据维度。

## 历史验证记录

以下记录对应 2026-12-04 的旧数据和当时的双窗实现，保留用于追溯；不代表当前单矩形窗流程或新数据的完成状态。当前默认可视化最多为 5 段 × 3 帧，共 15 张。

### 初始验证（2026-12-04）

- 27 项自动测试通过。
- 历史双窗实验曾对 episode 000001、000801、001000 的44帧生成88份产物。该历史计数不代表当前仅矩形窗流程；旧产物不改写。
- 再次运行时 88 份结果全部复用；只读 `--check-only` 校验通过。
- 核对 100 份上游输入文件 SHA，无变化；逐份验证输出 SHA、中心深度候选、射线位置重建、有效性 mask 和 LOMO 身份。
- 当时 sigma 为 uncalibrated，物理速度轴未验证，因此该次候选全部使用全 Doppler 搜索。
- 这是三段航迹的功能验收，尚未执行全量 1,000 段查询，也没有训练网络或评价新的定位精度。

查询实现 SHA256：`2ea81fa9c707a28d72b2edef9796202612d72c5ee91adc3b766eca488de5f60d`（`scripts/*.py` 的内容绑定）。

### 绘图接入与试跑（2026-12-04）

接入绘图时发现已有全量 1,000 段、33,240 个帧/窗任务的完整数值查询。本次保留并复用它们，仅试画 episode 000001、000801、001000 的 frame 0、1，共 12 张双窗图片，覆盖 64 个成员观测。

37 项测试通过，包括原有 27 项数值测试和 10 项绘图/入口测试。再次运行及只读检查均复用全部 12 张图。抽查 25 份既有数值文件及完成记录的 SHA 无变化，数值查询实现 SHA 也保持不变。另在临时输出目录验证了同一 shell 入口自动依次完成查询与绘图。

当时未启动全量绘图；已有完整数值查询时可用 `--visualize-only` 直接生成图片。

### 默认抽样优化（2026-12-04）

当时的绘图范围从 33,240 张改为 5 段航迹各 3 帧、双窗最多 30 张。该历史优化保持图像内容和质量，抽样变化不使已有相同图片失效，数值查询实现 SHA 和既有查询结果保持不变。

当时 44 项测试通过。在独立临时输出目录用旧数据完成 30 张抽样验证，复用已有 17 张、新生成 13 张；抽查 21 份数值文件及完成记录的 SHA 无变化。该次优化没有删除既有非抽样图片。

# GT 输入的群体 WAM

WAM 直接读取模拟器 GT 的成员身份、NED 三维位置、二维框、可见标记和观察机/相机位姿。独立于项目已有检测、深度、身份关联、融合定位及 G2 模型，不要求它们的权重、预测或完成标记。现有 800/200 episode 划分仅复用划分清单。

## 文件布局

目录参考 `code/uav_vision` 的入口、流程与核心代码分层：

| 位置 | 职责 |
|---|---|
| 根目录 `__init__.py`、`__main__.py` | Python 包初始化与模块启动入口 |
| 根目录 `run_start.sh`、`layout.py`、`requirements.txt` | 统一 shell 入口、项目路径和依赖清单 |
| `scripts/workflow.py` | 检查、训练、续跑、评价和规划的流程编排 |
| `src/data.py`、`src/geometry.py` | 因果 GT 窗口、批处理、坐标转换与动作几何 |
| `src/model.py`、`src/wan.py` | native 双专家模型与本地 Wan 适配 |
| `src/planner.py`、`src/controller.py` | 群体候选动作评分、单步执行决策和闭环控制接口 |
| `configs/`、`docs/`、`tests/` | 模型配置、中文使用文档和必要验证 |

本次目录调整只移动模块并更新导入与路径，不改变模型算法，也不启动训练。

## 结构与输入边界

当前 RGB → Video Expert；历史/当前 GT → 群体历史、独立成员与身份对齐轨迹 Token；带噪动作 → Action Expert。两个专家逐层共享投影后的注意力空间。训练联合优化视频与动作 Flow Matching，生成 8 步动作，控制时执行首步并等待新观测。

默认 `native` 是本项目独立、可训练的 RGB patch 双专家，用于先验证 GT 数据流和控制接口，不使用 Wan 权重。显式选择 `wan22` 则调用本地 FastWAM 的 30 层 Wan2.2 Video DiT（3072）/Action DiT（1024），共享 24×128 注意力维度；冻结的是其通用 Video VAE，Video/Action 主干默认参与训练。没有调用项目已有冻结感知模型。Wan 后端不加载语言或单目标 Tracker，以 GT 条件投影替代语言条件；配置中的 `hidden_dim/layers` 等描述本项目 native/条件编码，Wan 专家维度由适配器固定。缺少本地源码、依赖或权重直接报错，不切换后端、不自动下载。

输入只含过去和当前状态。成员槽仅由历史/当前身份确定，不读取未来成员列表。速度来自过去位置差分；缺失速度有独立 mask。过去已执行动作来自相邻实测机体位姿。未来 GT 位置、动作和 RGB 保存在独立 labels 中，不能进入条件编码；当前视频与动作在每一层都不能经未来视频读取未来图像。未来状态只用于监督/离线评价。

动作是 `[dx_body_m,dy_body_m,dz_body_m,delta_yaw_deg]`，在源时刻完整机体系前/右/下表达。先按源姿态平移，再更新 yaw；位移执行不再乘 dt。`future_dt` 是逐步物理时间间隔，当前数据为 1 秒，与渲染时间戳不同。规划器逐步维护机体姿态和相机安装外参。

## 运行

在项目根目录统一使用 `bash code/WAM/run_start.sh`，无参数执行 `train`，默认训练 GT 输入的 `native` 模型 5 个 epoch，可用 `--epochs` 显式调整。只读检查需要显式传入 `check`。默认设备为 CPU；所有命令可通过 `--device cuda` 显式选择 GPU。shell 的 CUDA 路径沿用公共资源选择器的空闲显存与锁约束；训练使用分配的全部 GPU 做 DDP，batch size 表示全局 batch。

```bash
# 默认完整训练：800 段 TRAIN、200 段 validation，共 5 个 epoch
bash code/WAM/run_start.sh

# 只读小模型检查：真实 validation episode 801，1个窗口，不保存结果
bash code/WAM/run_start.sh check --tiny --max-windows-per-episode 1

# GT/CV 反馈基线的单次动作规划，不要求模型权重
bash code/WAM/run_start.sh plan --tiny --policy feedback --max-windows-per-episode 1

# 小样本训练：产物与正式模型隔离
bash code/WAM/run_start.sh train --tiny \
  --train-episodes 1 2 --validation-episodes 801 \
  --max-windows-per-episode 3 --epochs 2 --batch-size 2 \
  --output /tmp/group_targets_wam_gt_smoke

# 用已训练模型生成单次动作
bash code/WAM/run_start.sh plan \
  --checkpoint /tmp/group_targets_wam_gt_smoke/best.pt \
  --max-windows-per-episode 1

# 独立的 validation 动作模仿评价
bash code/WAM/run_start.sh evaluate \
  --checkpoint /tmp/group_targets_wam_gt_smoke/best.pt \
  --validation-episodes 801 --max-windows-per-episode 3 \
  --output /tmp/group_targets_wam_gt_smoke/evaluation

# 正式 native 训练命令；本次实现未自动启动全量训练
bash code/WAM/run_start.sh train \
  --config code/WAM/configs/gt_native.json --device cuda

# Wan 主干显式配置；需要安装该本地 FastWAM checkout 的依赖和足够显存
bash code/WAM/run_start.sh train \
  --config code/WAM/configs/gt_wan22.json --device cuda \
  --output results/joint_processing/WAM/gt_wan22
```

续跑在相同命令添加 `--resume`，可增加总 `--epochs`。来源、模型配置、样本范围、全局 batch、随机种子和学习率必须一致。默认正式产物目录为 `results/joint_processing/WAM/gt_native/`，包含 `best.pt`、`last.pt`、训练曲线 JSON、配置与来源绑定。新实现不覆盖既有感知/G2 权重或数据。RGB 在采样时解码，来源绑定包含元数据和帧清单；没有宣称全量图像内容已做 SHA 认证。

`plan`/`check` 从离线训练窗口构造样本。供真实环境使用的因果入口如下，它不要求未来帧、标签文件或完整 episode：

```python
from WAM.src.controller import GTController, run_closed_loop

controller = GTController(model, candidate_count=4, sampling_steps=10)
decision = controller.observe(current_gt_frame, camera_metadata, freshly_rendered_rgb)
first_action = decision['first_action'][0]  # 仅执行这一项

# 一个已初始化的环境实现 observe()/step(action)，即可运行闭环。
# observe返回(current_gt_frame, camera_metadata, fresh_rgb)。
# step执行源机体系位移和yaw增量并推进目标；返回是否终止。
records = run_closed_loop(environment, controller, max_steps=60)
```

环境负责相机更新、渲染和目标推进；不把未来目标路线交给控制器。不代为启动/接管 AirSim 场景。默认候选全部由 WAM 生成；`--include-feedback` 可加入确定性 GT/CV 候选，输出会记录实际选中了哪种候选，避免把反馈控制收益记为模型收益。

## 规划与评价边界

候选评分使用当前 GT 位置和因果差分速度做 CV 推演，不调用 G2，不读取未来 GT。同时惩罚最差成员出框、群体投影偏差、距离变化以及四维动作变化。候选平移按 5m/s×每步dt 规范化，yaw 限制为 10°/s；评分与执行使用同一组约束后的动作。

投影分数是几何入镜代理，不表示建筑遮挡、真实像素数或检测成功率。离线评价报告 GT 条件下的动作模仿与 flow loss，不报告实际新视角的闭环追踪准确率。执行新观察机动作后不能继续把原轨迹 RGB/IQ 当作新观测。现有数据仍是双方同速的脚本同步跟随，缺少纠偏/重捕覆盖；GT 输入也不解决这个训练分布限制。

## 检查

```bash
PYTHONPATH=code .venv/bin/python -B -m unittest discover -s code/WAM/tests -v
```

单元检查覆盖 GT 未来隔离、身份换序、动作对齐、视频因果掩码、双专家梯度、安装外参、群边缘覆盖与动作约束。CPU 小模型检查与真实 Wan/GPU/AirSim 运行是不同验证层次，不能互相替代。

本次验证（2026-12-11）：36 项检查通过；800 段 TRAIN 的首窗口 GT/动作契约只读核对通过。真实 episode 1/2 的 6 个训练窗口、episode 801 的 3 个验证窗口完成 CPU native 两轮训练，并成功从 checkpoint 续跑第 3 轮。小样本产物位于 `/tmp/group_targets_wam_gt_verified_20261211/`，不是正式训练结果。Wan 适配器完成小组件注入及本地 API 契约验证；真实 Wan 启动检查明确因当前 Python 环境缺少 `einops` 报错，没有静默回退。当前环境 CUDA 不可用，CPU DDP 的本地 Gloo 通信被沙箱权限阻止，尚无 GPU/DDP 或 AirSim 实测证据。

目录整理验证（2026-12-11）：参照 `uav_vision` 分为 `scripts/`、`src/`、`configs/`、`docs/`，全部 45 项检查通过。六个核心模块移动前后内容 SHA 完全一致；启动脚本可从其他工作目录调用，`python -m WAM` 入口也通过检查。旧三轮小样本检查点生成的动作与移动前完全一致，并在临时副本上成功续跑第 4 轮，原检查点保留。`layout.py` 和 `configs/source_migration.json` 仅对精确审计的路径/源码组合复用历史身份，实际执行源码与迁移清单 SHA 单独保存；新增或修改运行源码仍会使旧来源兼容失效。

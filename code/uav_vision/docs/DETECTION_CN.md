# 视觉检测

唯一入口：`bash code/uav_vision/run_start.sh`。训练、检测、定位、关联和可视化按依赖顺序检查；完整产物通过来源校验后跳过。GPU 自动选择利用率低于 50% 且显存满足要求的设备，CPU 阶段不申请 GPU。

训练划分读取 `configs/dataset_split.json`：episode_000001–episode_000800 为 train（13,397 帧），episode_000801–episode_001000 为 validation（3,223 帧）。无单独 val/TEST 集合。原始 data/protocol.json 和 data/splits.json 用于采集来源核验，视觉训练清单独立于采集协议。

模型为 DINOv3 ViT-S/16 + FPN + Faster R-CNN。原始初始化文件在 weights/uav_detection/models/deimv2_l_coco，只加载其中 DINOv3 backbone 张量，检测头重新初始化。默认每卡 batch 为 8。已有 batch=4 或 16 的断点可在重启后恢复最近完整轮次、模型和 AdamW 状态；进度按新 batch 重算，warmup 按原样本量衔接，保持原学习率。续训保持 GPU 数量，允许自动选择其他同数量设备。检测器按 validation AP 选择 best.pt，并记录 training_partition_sha256。划分不符的旧权重不能跳过新训练。旧训练文件保留在 results/uav_vision/.workflow/previous_partition/。

检测默认置信度 0.8，进行几何排斥、8 像素中心距离去重和仅依赖历史帧的误检过滤。检测不维护第二套 Track ID，检测图片仅显示框和置信度。原始单帧候选和时序保留框分别记录；GT 仅在事后检测评价中使用。

输出位于 results/uav_vision/detection：

- training/dinov3_fpn_uav/：新划分的权重、训练/验证报告及断点。
- frame_features_cache/episode_XXXXXX/：带来源与文件校验的框、分数、1024 维 ROI 特征。不同权重缓存不能混用。
- dinov3_rgb/episode_XXXXXX/：全部 RGB 检测图片和逐帧 JSON；汇总报告和 frame_index.jsonl 在根目录。
- dinov3_rgb_errors/episode_XXXXXX/：误检/漏检图片；绿色 TP、红色 FP、蓝色漏检 GT。
- prediction_results/current/predictions/episode_XXXXXX/：供四模块共用的检测数据接口。

检测和定位使用同一视觉训练清单，模型训练完成后对全部 1,000 段、16,620 帧统一冻结推理。检测输出进入二维中心/尺度/运动关联，先生成唯一 ID，再调用单帧深度头；不做背景仿射补偿，深度不参与身份匹配。关联 ID 及定位误差图片归 association 和 localization 模块。日常输出按 episode 直接保存，不增加 train/validation 分组目录。总指标包含训练数据，泛化表现看 validation 分组；当前没有独立 TEST 指标。

# 当前数据构造状态

当前已生效（2026-12-09）：用户授权优化发布前重复全量验收，本条替代历史“最终发布必须再次全读所有RGB/IQ”的执行要求。保留原生成阶段的完整内容、数值与来源验收；发布复用生产echo的精确属性证明（内含采集凭证、配置、来源、库版本和每个RGB/IQ文件dev/ino/mode/size/mtime_ns/ctime_ns），不是只看passed标记。逐段检查元数据SHA、计划、帧序号/清单、RGB资格SHA与IQ来源绑定；缺少/失效证明仅该段回原完整SHA/解码/数值检查，读取期间或提交前文件变化拒绝发布。默认4个CPU线程（沿用--validation-workers 1..16），任一失败取消未启动的检查；正式--validate仍全读。最后保留syncfs、清单SHA、原子交换和提交后旧数据清理，不改变生成物理逻辑。

本轮原发布日志出现KeyboardInterrupt，随后已实测launch_guard及全部workspace锁空闲；未发送任何停止信号。通过原resume_verification_update的v2顺序事务直接应用了协调器和发布器，当前不再待激活。事务分别位于reports/resume_verification_upgrade/1eebf3feeacf0c77/与2a90190373d94ebb/；仅未来实现身份与生产marker/status同步，原始RGB/IQ、规划资格、phase_state和既有缓存字节保留。发布器精确迁移记录源文件before/after stat，仅允许该publisher文件的精确SHA更新复用历史属性证明；其他生成器/验收器/配置/数据变化不允许替换签名。已有调度锁优化一并应用，4处原修改保留，源SHA与中断恢复检查仍在。

完整1000段RGB/IQ状态直接进入发布来源索引与验收，不再回跑生产阶段或等待GPU/场景；调度器对完整状态仅作资源提示，发布器仍验收实际文件。发布进度改为0/1000段，并显示凭证复用/完整检查数，汇总与落盘分别标注；reports/publication_progress.json供唯一shell和只读monitor共用。未自动启动生成或正式发布，由用户原build_dataset.sh继续。

验证：真实8段306帧新旧库存完全一致，原串行完整验收11.7094s、复用1.9887s（减少83.0%，局部样本，不是全流水线保证）；断言零RGB/IQ内容读取/解码。临时夹具覆盖缺缓存回退、同尺寸损坏恢复mtime、额外/缺失文件、错误IQ形状、中途修改拒绝；1000项轻量编排夹具验证最大并发4、排序清单、失败阻止发布、事务提交/幂等。精确SHA迁移、运行锁拒绝、两步中断续放、v1兼容、历史publisher属性证明限定、259/1000显示与落盘/错误/完成显示检查通过。夹具发布日志不能解释为正式数据已覆盖。 应用后新进程只读核对全部1000段，1000份echo凭证均匹配（含精确publisher迁移），4线程耗时67.2635s，RGB/IQ内容读取为0；实际episode_000001发布库存复用成功。该67秒仅为全批凭证核对，不含生产来源索引、库存汇总、syncfs和正式提交；未启动正式发布。

新路径只适用于生产echo且camera_optical_center；从原子只读的scoped master取快照，在全局锁外执行原select_episode_config及光心模型独立子进程验证。非生产/规划/body/旧式进程内RF验证保持原串行路径，禁止并发修改共享RF模块状态。每个worker仅缓存一份按episode/scoped RF/plan/捕获meta+frames/原IQ metadata路径属性/验证来源绑定的配置；输入变化重新验，验证前后变化拒绝缓存，返回深拷贝防止不同成员污染。生产只读取冻结station并核对，不新增station也不持锁重写主配置；其他模式的站点写入仍保持原锁。显示区分“准备IQ配置”“等待核验”“核验”，不把准备时间一直显示成核验。

验证：12线程模拟每次80ms验证，旧全局串行0.968s、并行0.108s（模拟调度测试，非全流水线提速保证）；最大并发1→12，重复sync零新增验证；其他线程持全局锁时准备可完成。mutable返回隔离、不同episode不串用、输入中途修改拒绝、冻结station不一致拒绝及非生产回退通过。真实episode_000001新旧配置/输出路径完全相同，首次原路径7.855s/新路径5.400s（当时负载下单例）、复用0.024s；不据此声称真实12卡线性提速。空闲激活、活动锁拒绝、来源漂移、幂等及中断恢复回归通过。未启动GPU生成或修改运行中任务。

当前生效状态（2026-12-09）：核验流程合并、采集凭证汇总与IQ原卡续跑均已应用。用户最新授权进一步减少全部不必要的重复核验，本条取代旧约定中“所有IQ核验绝不缓存”的限制：保留完整数值/SHA验收，但允许复用精确文件状态绑定的验收证明，最终发布按顶部规则复用精确凭证，缺失或变化时完整读取。

本轮single_IQ_verification_reusable_receipt_v1已在任务自然处于interrupted、launch_guard及所有已知workspace锁均空闲时应用，未向任何进程发信号。精确源码/状态/marker迁移保存在reports/resume_verification_upgrade/8997f26b0ebb8e12/transaction.json；原始RGB/IQ及旧phase_state保持原样。当前不需等待下次激活，直接用原shell续跑。没有启动新的采集/IQ生成。

IQ检查链：保留生成器check-only逐文件完整核验（含原物理来源、实际GPU、SHA、dtype/shape/finite及行信息）；父进程在该命令前后绑定capture/配置/来源/库版本、manifest和每个IQ文件dev/ino/mode/size/mtime_ns/ctime_ns。仅本次成功命令且快照一致，可在写凭证时复用已验收SHA和源配置，省去第二次大文件读取/来源子进程。worker输出原子改名发布允许外层目录变化，但所有内层文件和IQ子目录身份必须相同。新输出完成凭证后保存独立resume_checks/echo.json；收尾/续跑匹配精确签名才复用，变化/缺失/损坏缓存回原完整检查。旧输出无该记录时，必须真实完整验一次才建档；不从passed标记凭空生成可信缓存。显式rebuild保留原路径；发布端现采用顶部记录的凭证复用和逐段完整回退。

采集检查继续使用v2：plan/capture凭证内容与RGB/相关源配置绑定，IQ状态写入和调度器变动不再使采集验收失效。record_phase(capture)也复用已认证的qualified inventory，避免每生成一段IQ又解码一次RGB。来源代码/配置改变仍需独占迁移或重启，不能静默混用。

验证：合成小型复数IQ夹具覆盖跨进程式缓存复用、禁止大文件读取/来源子进程、同尺寸恢复mtime损坏、增删IQ、NaN、dtype/shape、过期命令证明与配置变化拒绝；原子目录发布保持证明、损坏不提交有效缓存。真实40帧episode的完整输出与历史凭证一致，复用重建输入与历史输入一致。该段首次含来源核验6.83s，复用0.057s，仅为局部样本。已对当前164段/6648帧约64.9GiB完成首次完整验收建档，16 CPU进程69.508s，失败0，生成IQ=0。新进程实跑默认4线程1000段checked_episodes(('echo',))为15.074s，识别164段已完成；断言零IQ大文件读取、零来源核验调用。该次验证时5段失败仍待原卡续跑；当前1000段RGB/IQ已全部通过，发布尚未完成。激活锁、源码漂移、幂等、中断重放回归通过。

重复校验优化：用户授权精简重复RGB/几何验证。已核实并SIGINT停止speed5协调器，保留423段通过资格与原始RGB。reports/validation_reuse_upgrade在launch_guard+idle_workspace独占下快照原源码/status/marker/保护输入，仅迁移未来build_dataset.py与build_dataset_parallel.py身份，旧计划/资格/来源不改。首次阶段任务检查与屏障检查默认4个CPU线程按episode并行（--validation-workers 1..16），结果按原episode顺序汇总，线程不写任务状态。几何成功缓存推广至规划/生产同进程；RGB成功解码和SHA仅缓存进程内摘要，不保留图片数组，绑定PID/路径/预期尺寸/dev/ino/mode/size/mtime_ns/ctime_ns，最多65536项；源码/配置/网格变化要求重启，失败、删除、同尺寸恢复mtime和读取中变化均不复用。生产进入echo预检时只有本进程已经完整验过且_ready_stamp仍完全一致的capture可跳过重复validate_dataset子进程；消费结果时再次核对全部依赖，缺少证明仍跑原检查。IQ数值/SHA和最终发布验收不缓存、不删除。8段365帧同机小样：原串行10.86s、新4路首次4.37s、同进程再次0.66s（约60%/94%减少），不是全批提速保证。真实资格复用、源码/依赖绑定、损坏/变更/尺寸/PID/删除拒绝、线程顺序与取消、无证明回退全部通过。未启动新City10/全批；用户原shell续跑。

当前流水线（2026-12-09用户确认仅混合IQ）：保留航迹、RGB采集与混合复数IQ，取消数据构建入口后续RD/AE/四维谱及谱图生成。进度为1/4规划与试渲染、2/4采集完整性、3/4混合IQ、4/4发布；完整性验收仍保留规划与IQ物理检查，不能误删其中用于验收的FFT。发布只替换data、同步echo_config和800/200划分，不依赖HDF5/谱图，不改历史雷达谱；BS_echo独立入口保持。此前IQ-only改造时用户已启动的新speed5批次经SIGINT正常停止，保留当时64份原始通过资格与RGB（当前进度以顶部记录为准），混合IQ尚未完成。独占迁移reports/iq_only_pipeline_upgrade更新未来协调器/发布器源身份，原计划、配置、资格、RGB来源不改；不兼容的未完成搜索游标留证。临时检查包括真实RGB/复数IQ读取及缺失拒绝、实际协调器流程（阶段worker桩）、1000条轻量事务夹具的发布/恢复及历史谱不变；不等于全批实采/IQ已验收。由用户原build_dataset.sh续跑，未自动启动新任务。

当前生成规则（2026-12-09固定5m/s纯跟随）：观察机与全部群成员每个物理1秒步长模长固定5m；以共同群中心路线+固定观察机偏移实现，直线/转弯/混合均保持速度模长。观察机保持下方仰视，pitch/yaw段内固定；metadata明确scripted synchronized而非因果追赶。mode=synchronized_fixed_speed_track_v1作为expert策略可选扩展，旧无mode的expert/v4仍独立兼容。第0帧起全部track，start=0，approach/nav计数0，hold和stationary禁止；每段冻结均匀30–60个完整跟随帧（不是裁去旧接近帧）。独立验收检查双方固定步长、相对偏移、阶段、完整帧数；实际动作命令采用名义5m并保留既有浮点采集容差。默认shell和monitor暂存根改为replacement_fixed_speed5_30_60；原覆盖事务保持，全量RGB与混合IQ验收后才替换data（不生成或替换雷达谱），不复用旧速度RGB/IQ。

本次没有启动真实City10/全批或训练。旧fixed_counts暂存目录在开始修改时已不存在，原console尾部为目录缺失导致退出，进程核查无活动构建器；不能把此情况描述为旧全批完成或已发布。正式data未修改。临时源码快照在/tmp/cgt_speed5_sources；测试在/tmp，未向源码添加测试文件。三种运动×30/60帧速度/可见性/纯跟随回归通过；真实地图生成54帧并独立validate_plan通过，错误速度/阶段/截短拒绝；模拟采集格式float32位姿与固定5m动作验证通过，旧正式v4计划仍通过。没有声称已验证新全批雷达选站成功率或实采成功率。

最新运行参数：四个.sh和共享GPU调度默认空闲显存严格>20GiB（20GiB整不通过），利用率不限、使用全部合格卡。build_dataset.sh默认传入--render-max-fps 30，作用于规划试渲染和后续采集，保留显式参数覆盖；物理时间间隔不变。只修改入口/共享调度，不修改冻结生成源码或历史帧记录，不热更新运行中任务。

恢复凭证调用链修复（2026-12-09）：实测receipt_inputs(capture)每段5.29s，其中optical_echoes的独立IQ来源校验子进程4.30s；此前缓存优化漏掉了已存在IQ时的config选择支路。prepare_production_run改用已认证production contract的plan/RF绑定及实际plan/metadata/frames/validation/qualification小文件SHA恢复采集凭证，入场再次核对主echo_config；不调用IQ选择器、不启动子进程、不重写相同凭证。IQ阶段及最终发布的来源/数值校验不改。真实1000段恢复3.91s、零子进程且原凭证字节/mtime不变；篡改配置/帧/资格/报告拒绝，带匹配凭证的重新验收报告允许。正常停止984661流水线后在reports/receipt_restore_upgrade独占迁移未来协调器身份，1000段RGB、12段已完成IQ保留；不代启动IQ生成。

当前生产续跑核验（2026-12-09）：1000段规划/RGB已完成、12段IQ已完成，其余988段继续。用户再次启动曾停留来源复核，核查后该启动器已退出；未发送成功信号终止新的IQ任务。修改在launch_guard+idle_workspace下保留reports/production_resume_upgrade证据，仅更新production的未来源码身份，planning_workspace/status/资格/数据保持原字节。

production_contract默认严格完整校验，只有生产续跑显式resume=True才允许使用qualification属性缓存；Builder仅对普通生产RGB的plan/capture完整成功核验写resume_checks缓存。记录绑定输入路径/清单/大小/dev/ino/mode/mtime_ns/ctime_ns、来源凭证、配置/源码/网格/历史迁移依赖；变化、缺失、损坏缓存、失败或读取中变化回到完整校验，不能直接信任完成标记。恢复凭证内容相同则不重写。显示“续跑快检”；首次无缓存仍需完整校验建档。IQ输出保持真实读取、数值和SHA核验；最后发布仍默认完整production_contract+独立episode_inventory读RGB/IQ。临时真实episode副本验证：跨进程缓存复用、同尺寸恢复mtime损坏拒绝、额外/缺失图像拒绝、修复重新验证、源码漂移、读取中变更和严格默认入口均通过。 现已完成1000段首次完整采集建档；新进程断言不允许读RGB内容/phase_outputs仍全部通过。全批来源快检48.45s，16个独立CPU进程验证全部plan/capture缓存4.97s；后者为检查工具并行度，不代表默认4线程启动耗时或全流水线用时。未运行新IQ生成。

上一轮边界采样修正保留external_silhouette_support_v2：覆盖率针对外轮廓，80%门槛与像素/对比度/曝光阈值保持，原全边界覆盖率另存；原994段仍原测量证据，新6段实采后全部通过。reports/boundary_sampling_upgrade原迁移和源证据保持。

场景退出修复仍保留：owned_scene退出等待5s TERM+15s KILL，小于调用者30s超时；剩余PID状态诊断、UID/命令/start_ticks身份检查不变。历史独占迁移reports/scene_shutdown_wait_upgrade和capture_optimization_upgrade均保留。

前次采集优化仍保留：无损uint32分割颜色匹配与sealed memfd计划预检复用；完整质量公式与门槛不变。

本次迁移reports/capture_optimization_upgrade保留原源码/marker/status、全部原资格与数据SHA；历史资格仅凭这次精确来源迁移兼容，不改写receipt。5个未完成活动搜索文件留证后按原冻结场景/种子重新搜索，364段通过数据保留。36例5–10成员通过/失败/边界/未知标签/非连续数组质量指标逐项相同；计划/SHA/依赖/父PID/未密封FD反例拒绝，实际父子进程pass_fds和collector入口测试通过，没有新RPC。完整验收复用检查在迁移transaction.validation记录。源文件恢复必须使用本次显式事务，不得修改历史源身份。

性能边界：此前离线真实RGB+实际框尺寸+合成分割轮廓测得质量检查每帧约187–242ms→20–27ms，推算每段省约5.6s；旧采集器的第二次计划验证采样约1.8s，新子进程验证凭证约5ms（不含Python启动），整段预计约6–7s机会，未进行真实采集吞吐对照。不要把合成分割或未实施的常驻采集/批量RPC收益称为实采收益。FPS仍30，不自动更改为100。

已实现每Worker一个独立串行planning_service，默认启用persistent_planning；每次请求调用原group_planner.main，参数、RNG、搜索、站表重新创建，静态距离场（最多2个mmap）、地面三角形/KD树及完整UAV网格缓存跨请求复用。源代码/静态配置内容及地图/网格身份变化拒绝继续，不热更新。超时、中断、Worker结束和父进程消失均回收服务。冷启动兼容参数--no-persistent-planning保留。原stage_timing记录服务PID、执行时间及field/ground/mesh命中数，原plan.log与统一进度不变。首次启动仍需初始化，常驻内存保留到worker结束。

验证：真实地图完整几何及独立validate_plan通过；完整group_planner成功流程冷/热结果除计时字段外一致，基站与写出echo_config相同；重置临时配置再请求仍读取新配置。连续失败重试使用同PID且地图/地面各只加载一次，mesh命中增长；源变化退出78、超时、SIGINT、父进程在活动请求中退出的回收均通过，所有测试子进程已回收。CPU单案例失败冷3.087秒，常驻首3.106秒、热0.050/0.101秒；成功冷4.119秒，常驻首5.215秒、热0.958秒。仅为离线小范围对照，不代表5GPU整批或试渲染吞吐。临时验证脚本未放入code。

升级通过reports/persistent_planning_upgrade独占事务：原源码/marker/status留证，5份历史资格与全部既有计划/配置/数据保持SHA；仅未来实现身份迁移，不伪改旧采集来源。不存在需要移动的活动未完成搜索游标。修改生产文件仅scripts/group_planner.py、scripts/build_dataset_parallel.py，新增生产模块scripts/planning_service.py。后续源码变化仍必须正常停机与显式事务，不得忽略冻结身份检查。

现行数据配置：整批1000段重新生成，固定line6/v7/ring8/grid9/cross5/diamond8/double_column10；覆盖5–10架，group_size_policy=fixed_per_formation_v2，balanced_fixed_formation_cells_v2。7种队形各143段（双列142），8架为环形及菱形合计286段；5–10m间距、水平队形、观察机仰视、30–60帧、64MHz/128点、矩形窗。原replacement_30_60的983段保留但不混入此新批次。全部新RGB/光心IQ/矩形窗谱验收后才事务覆盖正式data。GPU利用率不限，空闲显存严格大于20GiB，使用全部合格卡。

先前场景归属修复保留：原始City10 wrapper做资源校验时可能尚未exec引擎，不能只凭argv含City_10判断；owned_scene精确校验env/bash/engine启动链、start_ticks/UID/PGID/settings，拒绝PID复用及外部端口接管，停止确认退出后才标记stopped。旧残留42121/42122/42123已核实归属并清理；历史迁移reports/scene_startup_identity_fix保持。


当前恢复状态（2026-12-08）：replacement_30_60已安全停止，977段规划与采集验收通过。第16/17/22/676段是中断采集，第24段是质量失败候选，第80段39帧完整但未提交资格/阶段凭证；6段原计划SHA与所有权一致，原始数据未删除或补标通过。修复协调器phase_tasks与render_planning：核对原计划、采集所有权及metadata绑定后可重新排队，完整采集只验收，中断采集留证后重采，质量失败使用原reject/redraw。非法归属、SHA变动、丢失已接受凭证或下游IQ仍拒绝恢复。用户重新启动原build_dataset.sh执行恢复，不自动启动场景。独占源码迁移记录reports/candidate_recovery_upgrade，977份历史凭证与全部原计划/配置/采集元数据SHA保持；规划算法和采集器源码未改，原搜索游标继续有效。验证包括真实6段队列分类、6份原计划经生产planner复用且逐字节不变、临时副本第80段完整验收与资格/阶段凭证及重复检查、未完成数据完整留存、明确质量失败路由和7种非法证据拒绝。已恢复完整采集的资格记录注明验证时source实现，不追认旧采集source哈希。

最新资源调整：所有GPU入口默认空闲显存≥40GiB（40960MiB），利用率不限、使用全部合格卡；四个shell显式CGT_GPU_MIN_FREE_GIB=40，共享调度默认同步，取代此前24/12GiB。未中断或重启当前任务，下次启动生效。

2026-12-08最新资源策略：用户进一步明确取消GPU利用率限制，覆盖此前80%默认。四个shell统一CGT_GPU_MAX_UTIL=none，共享调度默认None而非100（严格小于100仍会排除满载卡）。只按原显存门槛/可见设备/项目锁选择，使用全部合格卡；显式数字参数仍可筛选。None序列化为JSON null，等待日志显示utilization unrestricted。100%利用率选入、显存不足/占用锁/可见性过滤、默认自动卡数及资源预览验证通过。未启动任务；旧等待进程须由用户Ctrl+C后重启原shell加载新策略。

2026-12-08删除全部Hann执行逻辑：任务已正常停止于966段通过。BS_echo专用入口windowed_spectra.py删除；四轴只生成单位权重；规划CPU/CUDA/检测参考及提案响应改为矩形窗。融合查询、可视化、诊断、共享证据、定位及H2/H2.5仅接收rectangular，删除双窗比较与对应报告要求；H3离线研究门槛标记rectangular_only_v2，不追认历史双窗结论。旧配置中的proposal_score_kind和历史来源/结果保留原值，不能篡改旧证据。全部旧冻结源码及状态保存在reports/rectangular_only_code_upgrade；新执行身份已显式迁移、966份原验收不改写；6份未完成搜索游标/反馈原件留存于该事务目录，后续按原场景种子重新搜索。90项雷达/查询回归、31项定位相关回归通过；真实IQ单帧HDF5+PNG及check-only复用通过；矩形窗四维功率与旧实现逐元素相同，新的无窗解析混合目标距离剖面与合成IQ一致，H2/H2.5内存物理控制通过。966份旧收据绑定、3段实际RGB全校验与configure_planning_root续跑初始化通过。未生成全量新数据或重训模型；用户重启原shell续跑。

2026-12-08统一shell调度：四个项目入口默认CGT_GPU_MAX_UTIL=80、gpu-count=auto。共享调度器不再从检测器旧配置固定GPU池，视觉workflow不再把断点world_size转换为固定卡数。检测器允许epoch边界变卡数，记录旧/新源码及GPU配置；深度训练核验原始模型/数据/配置签名后保留best/last血缘，另记执行源码、GPU数量与迁移历史。每卡batch不变，总batch随卡数变化；优化器和已完成轮次保留。17项视觉回归与调度边界/无可用卡/旧固定GPU池检查通过。保留显存、CUDA可见范围、UUID锁；纯CPU直接执行。此次未改冻结dataset scripts、未中断正在构造的任务，新调度下次启动生效。

2026-12-08场景复用上下文修复：用户续跑到901段通过后，第24段图像质量拒绝触发协调器线程直接调用OwnedScene，误用主进程默认42110设置与GPU4实际42124端口比较，导致整批停止。现仅修改build_dataset_parallel.py，在worker独立环境子进程检查原租约，不修改全局os.environ；0为可复用、3为无可复用租约、其他退出码保留基础设施错误。真实并发GPU0/GPU4配置解析、环境不串扰、返回码与失败分支已验证。没有放宽归属/图像质量门槛，未启动实际采集。停止与独占锁下通过reports/worker_scene_context_fix记录旧源码/状态/marker、901份验收绑定及新源码；无未规划活动搜索游标，已完成数据不变。第24段原质量拒绝记录保留，续跑按既有reject事务重抽。此前900段数字为上次修改时的状态。

2026-12-08取消默认Hann：build_dataset.sh改为五阶段，只生成、验证、发布矩形窗谱；BS_echo/run_processing.sh以及多模态查询/可视化/定位训练默认rectangular。当时保留历史入口；随后用户明确删除源码中的全部加窗分支（见下述当前记录），已有结果仍不改写。当前任务已正常停止在900段通过；reports/rectangular_only_upgrade保存原源码、状态、marker与保护文件SHA，并显式更新未来源码身份，原900份验收不改写。用户重启原shell续跑，本轮没有启动全量生成。

2026-12-07：用户最新将总帧数指定为30–60帧，连续合格跟随同步为20–30帧；仍为水平编队、全程仰视、64MHz带宽、128频点。旧60–120帧replacement任务已安全中断，92段通过产物保留；新30–60任务已由用户启动，实际进度以replacement_30_60/reports/build_000001_1000/status.json为准。正式1000段/16620帧data、原RGB/IQ和既有模型仍保持。

- 队形：horizontal_seven_formations_v3，line/v/ring/grid/cross/diamond/double_column，5–10成员，最小两两中心距5–10m；每帧成员几何中心同高，队形世界朝向在该段内固定。七类按槽位分配，1000段为六类各143段、double_column142段。历史十类几何仍按旧版本读取。
- 相机：1280×720，HFOV90度。观察机初始离当地地面15–35m，群体位于其上方；固定机体正俯仰15–30度，roll=0，rigid camera mount沿机体前方0.46m。逐帧验收光心低于全部成员至少2m、群中心仰角10–40度、光轴向上、无遮挡及原像素/对比度门槛。固定pitch使现有xyz/yaw动作仍可表达完整轨迹；不是飞行动力学仿真。
- 运动：expert_follow_v1，群2.5m/s、观察机不超过3m/s，真实帧间隔1s；直线/转弯/混合，总长30–60帧/段，连续合格跟随20–30帧。配置两处策略、控制器默认值和帧数公式已同步；历史完整显式策略仍按自身记录校验。
- 雷达：64MHz、4.9GHz、PRI=2.5ms、40脉冲、128频点、16×16阵列。距离间隔2.342128578125m，无模糊距离299.792458m，最后距离轴采样297.450329421875m；Doppler10Hz及频率轴[-200,190]Hz保持。每段固定地面AGL10m基站，群中心50–250m，三个等宽距离分箱；新合同检查成员及观察机整个CPI的合法范围。回波数值内核不改，不代表重新认证历史群成员精确CPI相位。
- 产物：RGB/标签/轨迹→群成员加观察机光心的混合IQ→仅RectangularRD[128,40]、AE[16,16]、joint[128,40,16,16]。已修复构造入口仍引用删除的echo_processing目录的问题，现调用code/BS_echo。
- 网格依赖：新configs/visibility_mesh_sources.json来自原始外部mesh_buffer_manifest，20种vertex-map SHA均与冻结采集记录一致。历史selection_manifest已被删除，未伪造其文件或SHA；旧可见性几何通过明确的等价网格校验读取，新合同绑定新清单实际SHA。

场景复用优化（2026-12-08）：当前replacement_30_60已正常停止在900段规划/采集验收通过，未启动新采集。owned_scene/run_batch/协调器对干净的图像质量拒绝保留场景：必须metadata明确失败类型、cleanup完成无残留、真实RPC对象列表无CGT对象、暂停且settings/进程/端口归属正常；租约绑定失败metadata SHA。失败仍返回非零、候选仍重抽；普通异常、超时、中断及清理/身份失败仍停止场景。下段仍执行原reset/位姿/分割ID/三轮预热，原FPS、图像门槛、规划及RF数值源文件不改。来源升级记录在replacement_30_60/reports/capture_runtime_upgrade/transaction.json，保存全部旧源SHA、900份原验收绑定和5423份保护文件SHA；只为这些精确旧验收提供来源兼容，旧receipt/metadata/RGB不重写，新采集记录新来源。未完成活动搜索游标迁移数量为0；本次停止造成episode_000474的19帧未通过采集已按原归属/计划SHA核验后完整存证，原计划保留供重采，不增加阻塞。原有4项阻塞未在本轮处理。临时CPU回归覆盖租约绑定、对象/暂停/RPC故障、实际run_batch返回码与worker质量拒绝分支，900个旧验收兼容绑定、3段真实RGB全哈希复验、篡改输入拒绝和冻结工作区初始化均通过；未进行新真实场景速度对照。根据既有41次引擎启动记录平均16.8秒估算可省去每次干净拒绝后的冷启动，不宣称全流程实测提速。用户重新运行原build_dataset.sh生效。

GPU自动调度（2026-12-08）：用户要求符合条件的全部使用，不固定数量。普通隔离任务不再从status恢复原GPU池；默认每次启动选取3次采样最大利用率<80%、剩余显存≥24GiB且项目锁可用的全部卡，至少1张即可启动。调度适配器runtime_schedule.py位于冻结scripts之外，持独占锁事务更新未来compute_affinity；通过数据/数值源码/配置与历史设备记录不改。原卡仍可用的规划游标继续使用；换卡的未完成搜索在resource_scheduling中保留原文件和SHA，再按原冻结场景/种子重新搜索，不能伪改旧GPU证据。活动任务拒绝重分配，生效需用户停止旧任务并重启原shell；本次未启动新生成任务。CPU隔离验证通过阈值/显存/锁过滤、2→3卡重分配、已完成文件保护、迁移重放、源码漂移拒绝、真实协调器1/3/5卡队列；实际--resource-plan只读预览选出0/4/3三张卡，选择以启动时实测为准。

唯一入口build_dataset.sh现在默认覆盖模式：在results/joint_processing/dataset_construction/replacement_30_60中按规划/实际渲染资格→采集完整性→光心混合IQ→矩形窗谱及完整性顺序执行；1000段全链通过后才用Linux目录原子交换替换data和矩形窗BS_echo谱，同步固定站表与前800训练/后200验证的输入清单。所有替换提交完成才清理旧数据，不留archive。publication.json及publication_artifacts.json保存恢复所需的inode、SHA与事务状态；中断后原命令继续。已发布任务重复启动只验证完成绑定，不再采集、不申请GPU。旧视觉/融合权重及结果不改写，其旧数据SHA仍保留，不可当作新数据训练结果。新发布schema为rendered_optical_center_dataset_v1，保留原始来源字符串与元数据字节，用新自包含校验代替历史32MHz的重放推导合同；不创建软链接。--validate显式只读检查当前data，--status查看默认替换进度；显式--output-root保留独立模式，加--overwrite才发布。配置/源码变化拒绝混用旧断点。--status和--monitor默认也指向replacement_30_60；旧replacement原位保留，不伪改旧合同或将其产物计作新30–60任务完成。此次只改代码并离线验证，没有启动新30–60任务。

本次30–60帧离线验证：21个固定种子样本中16个通过真实控制器和完整网格相对航迹检查，得到30/33/36/42/43/44帧，其余5个按原可见性门槛拒绝；3条真实地图/地面完整规划均为30帧并通过独立validate_plan。旧65帧完整显式合同仍可只读验证，但旧批次不允许以新配置续跑；临时新工作区正常冻结新配置，旧marker字节保持。唯一入口语法、--status/--monitor默认路径、分阶段屏障/失败不发布检查通过。原RF数值、仰视、队形、间距及渲染质量门槛未改，FPS仍120。原启动命令由用户执行。

GPU选择阈值（2026-12-07最新）：共享code/runtime_resources.py的choose默认与运行入口默认均从50改为80，即3次采样最大利用率严格小于80%才可选；项目所有使用该调度器的GPU入口同步生效。显存门槛、UUID锁、显式参数/环境变量覆盖顺序与续跑冻结亲和保持。此改动位于冻结规划源码之外，未启动GPU任务。

直接覆盖确认（2026-12-07）：用户再次要求直接覆盖数据集。默认命令自动启用--overwrite，启动时明确提示最终替换原data和双窗谱，--status显示overwrite=true、data_root=/data7/ysq/GroupTargets/data及replace_original_after_full_validation。replacement_30_60仅是过渡工作区，完整通过后事务替换并清理被替换旧数据，不产生另一套正式版本。尝试清理旧replacement（92段通过数据及恢复证据）被自动审批拒绝，原因是该删除不在“覆盖data”的明确授权范围；实际没有执行删除，采用保留旧暂存目录的替代方案，不影响覆盖原data。/tmp夹具已验证阶段失败不发布、逐交换边界中断续跑、提交后清理恢复、内容损坏/目标变化拒绝、RGB/复数IQ迁移后哈希完整性。正式data仍1000段，30–60任务未启动，不能把夹具发布日志称为正式覆盖完成。

以下为此前60–120帧配置下的验证与修复记录，不表示新30–60任务已完成。

本轮5–10m验证：7类×6种人数×5/7.5/10m共126组几何同高/最小间距检查通过；原始完整网格的42个固定抽样中31个一次找到合格视角，其余11个按原门槛拒绝；成功候选的全帧仰视和同高检查通过，不能将被拒绝候选计为完成，既有有界重抽保持类别/人数配额。临时目录覆盖测试通过逐步交换中断、提交后清理中断、重复续跑、内容损坏/目标目录改变拒绝，以及实际PNG/复数IQ搬迁后SHA验证；正式data未动。以下路线/RF离线验证来自本轮先前4–8m配置，不能当作5–10m全链实测：七类各一条真实地图完整路线通过独立规划验收（60–91帧）；一条真实地面固定站通过64MHz联合物理选址验收。生产数值函数生成的64MHz群+观察机混合IQ及Rectangular/Hann三个谱维度、有限性通过；整个CPI内成员越界、非水平成员、平视相机和相机高于目标的反例被拒绝。原episode_000001全部15帧可见性只读回归通过，5份RF数值模块与修改前逐字节一致。统一入口帮助、隔离工作区配置/源码冻结通过。尚未执行新配置的真实RGB采集或全量1000段生产，无法宣称全量成功率或新检测精度。

启动依赖修复（2026-12-07）：首次实际启动在capture阶段因assets/original_city10/launch已删除而失败，replacement已中断、0段通过，未覆盖正式data。已补回真实文件launch，直接调用/data7/ysq/OurVLN/Env/City_10/LinuxNoEditor中的原始可执行程序（不调用会chmod共享文件的City_10.sh，不创建软链接、不修改共享资源），固定核验可执行程序和唯一原始pak的SHA，必须传入独立-userdir。build_dataset.sh在申请GPU前执行仅依赖检查；--status直接只读查询收据，避免把已冻结的渲染规划误判为几何规划。新增入口和shell调整未改变已有批次的冻结Python源码/配置身份；依赖、动态库、入口预检、续跑身份检查通过，未代用户启动实际场景。

水平队形续跑修复（2026-12-07）：实际续跑在约4.3秒后因episode_000003的frozen_formation摘要丢失formation_geometry_version而停止；七类键被按旧十类合同二次校验。现仅在水平摘要中保留版本字段，旧十类摘要不变，并将Coordinator停止的真实error直接打印到stderr。已有replacement经独占锁与完整旧/新SHA审计升级协调器身份；证据位于reports/build_000001_1000/source_repairs/horizontal_formation_resume/transition.json，原源码、原marker/status及旧重抽journal保留。episode_000001/2/4/5计划SHA与全部配置不变。episode_000003第0代已认证377次几何提案/8个候选预算耗尽，通过原resampling.redraw提交第1代、同ring/UAV15/5成员/几何分箱；旧report/checkpoint字节不改，不跨源码重放旧游标。临时测试已通过五个水平摘要的重复校验、旧十类兼容、真实Worker命令续跑、冻结工作区验证；未启动GPU、场景或采集。

统一终端进度（2026-12-07）：build_dataset.sh前台启动现在经根目录progress_display.py展示统一阶段总进度，仍调用原runtime_resources与协调器；显示规划含试渲染/采集验收/IQ/双窗谱/发布，通过计数不包含失败或重试。原stdout/stderr完整追加到replacement.console.log，关键资源和错误信息直接显示；退出码、SIGINT/SIGTERM透传至自有子进程。--monitor默认只读跟随replacement，支持--once/--json/--interval和显式工作区，Ctrl+C只退出监控。该显示层位于scripts之外，不改变规划与数值源码身份。用户随后续跑暴露worker初始化stage=null与字符串混合排序TypeError，显示层退出触发了生成任务停止；终端Scene owner command错误来自旧episode_000540/capture.log，该次续跑只有plan事件，没有新capture事件。现null/空阶段统一显示准备，异常按resumed_unix与本次前台启动时间过滤，按阶段时间选取最近失败，协调器根因优先；旧计数标为失败记录/待重试，历史证据不删。普通进度渲染异常降级日志，健康子任务继续；停止信号行为保留。临时CPU测试已通过混合空阶段的真实前台子进程、旧错误屏蔽/新错误可见、协调器根因优先、注入显示故障后子进程完成和原退出码、原SIGINT转发及各阶段计数回归。336计划和冻结实现SHA保持，worker echo配置只含用户续跑正常新增站表；未重新启动实际生成，当前任务为interrupted，等待用户原命令续跑。0段通过不代表已有RGB验收成功。

场景归属及公共故障修复（2026-12-07）：实际record.command调用bash assets/original_city10/launch，旧OwnedScene.validate_record要求其中含大小写精确的City_10，导致五个健康场景全部在采集前被拒绝。现校验配置的准确启动脚本路径，仍核验settings/port/PID进程组/日志范围及真实进程身份。run_batch将初始化/归属故障标为78，Builder将其提升为CaptureInfrastructureError，Worker停止整批并保留原始错误，不再重试其他航迹。已向核实身份的协调器发送SIGINT，保留0段验收成功的真实状态；五个现有场景的进程/端口归属和RPC设置实测全部正常，随后仅回收该批次的自有场景。源码修复事务位于replacement/reports/build_000001_1000/source_repairs/scene_ownership_runtime/transition.json，保留原源码、marker/status、旧/新SHA与搜索证据。336份计划与17份配置字节不变；episode_000120/482/545尚未完成的源码绑定游标保留原件后重启搜索，场景、seed、代数、配额不变；其余现有路线可复用。临时测试通过错误入口/设置/端口/进程组拒绝、退出码传播与首错停止、冻结身份续跑、三条真实Worker续跑命令；episode_000001的65帧路线采集前检查通过。没有重新启动场景或实际采集，不能声称新RGB验收通过；等待用户再次运行原build_dataset.sh。

FPS隔离实测及清理（2026-12-07）：用户授权后台测试后，在独立GPU5场景以同一65帧路线、1280×720、paired RGB/seg、3 render ticks及原全部质量门槛，对120/240/240/120 FPS上限实测66.029/52.960/60.455/68.280秒；两档均值67.1545/56.7072秒，耗时下降15.5572%（1.1842倍吞吐），取图P95为2.0657/1.4487秒。260个计时帧全验收通过，记录位置一致且模态时间戳对齐；RGB字节跨轮亦不完全一致，不宣称图像逐字节等价。该结论仅为单路线每档两轮的上限测试，不代表实际达到240 FPS或正式五卡全量加速比例。测试场景已精确回收、GPU5锁释放；生产源码、正式120上限、原断点未改。随后用户明确要求删除本次调试代码，已确认无运行依赖后删除/tmp中的3个FPS临时脚本、启动指针及整份实验图片/日志/原始计时目录；原/tmp测试链接已失效，仅本段保留数字摘要，不再引用已删除产物为可读取证据。

新旧速度差异核查（2026-12-07）：正式旧data仍为1000段/16620帧，3–32帧/段、中位15；当前replacement启用了expert_follow_v1长跟随，配置60–120帧/段，已完成前73段中位60帧。旧episode_000001为15帧，新同编号65帧；两者均记录120 FPS上限、3 render ticks、paired采图。新规划阶段还执行完整RGB与分割采集和逐帧背景对比度/曝光门槛，合格图像直接留作正式采集；旧几何规划完成数与此进度不可直接相比。主要工作量变化是每段帧数约4倍及规划阶段合入真实渲染，而不能仅归因为FPS。当前生产仍running，不为解释耗时擅自改动冻结配置或正在生成的长航迹。

以下为历史技术记录，不代表当前默认配置或正在运行的任务。

## 历史代码与生成记录（不代表本轮运行状态）





全量规划及独立复核现已通过：1000条/16740规划帧，帧数3–32、中位15；10类各100、20型号各50，人数5–10配额180/180/150/170/170/150，逐条与父批配额一致。正式capture已启动（GPU1/4/5），完成数以production_000001_1000/status.json为准，不把规划帧计为已采集帧。20条pilot的现有RVWM Dataset读取与字节保持的目录迁移读取检查也已通过，未启动训练。

生产暂存目录为 `batches/clear_approach_v4_1000_20261120_speed3`。后台流程会等待完整规划，执行实际采集、混合IQ、FFT和独立验收，再以可回滚事务替换原data/、plans/、previews/、站表及FFT结果；原数据在验收完成前不动。旧文件先隔离到该批次 `reports/publication_archive/`，不能在事务未验收时删除。当前准确状态以 `reports/pipeline_status.json`、`reports/build_000001_1000/status.json` 及后续 `reports/production_000001_1000/status.json` 为准；还不能称1000组已经生成或已经覆盖。

已完成新参数小批20组/382帧的实际端到端验证，全部帧通过原门槛；最小实际像素88、框短边7px、长边23px、面积175px²。实测观察机步长2.999882–3.000152m、目标2.499823–2.500117m；无depth，原生non_blade_mesh_aabb_v1中心。382份混合IQ及FFT结果完整验收。小批FFT在5m一对一后验匹配下群召回428/2090=20.4785%，观察机306/382=80.1047%，全候选precision734/799=91.8648%；全成员检出帧0/382。它不是视觉检测召回，也不代表全量总体结果。正式证据见暂存批次 `reports/pilot_validation.json` 与 `reports/pilot_end_to_end.json`；小批完整文件仍在 `/tmp/rvwm_speed3_pilot`，不计入正式1000组。

清晰度规划修复：保留完整mesh凸包做FOV/相互遮挡检查，用已有1000个实测首帧、按机型40条拟合/10条留出，估计分割像素/凸包面积和实际框/投影框的保守比例。采用拟合集1%分位×0.95，只用于规划筛选，实际门槛仍为64像素、短边5px、长边20px、框面积96px²、8px边距、2px投影间隙。200条留出共有1491成员，下界覆盖98.46%，但旧距离上预测通过0条，故不能据此宣称新的接受精度；新近距离航迹必须实际全帧渲染验收。校准证据在原 `reports/planning_site_optimization/regression_summary.json.rendered_clarity_calibration_v1`，配置绑定其内容SHA。新数据依然是经过可行性与清晰度筛选的条件分布，不是无筛选均匀样本。


搜索预算修正：首轮32套/槽完成987组，13组耗尽；补充纯几何检查在原约束下为全部13槽找到候选（最迟首次候选第234套）。首轮完整归档在暂存根 `reports/search_budget32/`，新的已认证规划工作区将上限提高到1000套/槽，仅补缺13组；987计划及预览SHA保持。继承与逐项纯几何排除证据见 `reports/search_budget_transition.json` 和对应episode的pure_geometry记录，旧marker不重写。所有机型/编队/人数/分层/family配额、间距4–8m、视角和图像门槛不变。这仍是受约束条件抽样，难例会集中在可行间距子区间，不能声称入集间距均匀。当前准确状态读取实时JSON。

代码原位修改为 `configs/dataset_config.json`、`scripts/group_visibility.py`、`scripts/clear_approach.py`、`scripts/plan_validation.py`。原三份RF数学核心未改。旧合同无新预测字段时沿用旧语义，5份旧计划回归通过；100个独立几何场景89个首轮可行，其余按固定class/asset/N/family配额重抽；所有源码AST检查通过。发布事务成功、失败回滚、完成后重入均已临时验证。旧首帧审计仍保留在 `batches/clear_approach_v4_1000_20261120/reports/first_frame_quality/`，旧e975不重标为新速度。


实际渲染补采：全量采集发现少量真实清晰度失败（例如e50最后一帧，前16帧有效），没有改标成功。`/tmp/rvwm_speed3_repair.py` 已在宿主机后台运行；源码及SHA保存于 `reports/repair_execution.json`，总控状态为 `reports/repair_status.json`。它等待本轮生产彻底停止后，仅对capture.log中明确的原清晰度失败进行同配额重规划，归档旧plan/失败帧/生产marker/收据，保持通过数据与IQ字节，正常初始化新的规划/生产证书并补采；最多8轮、每槽总计1000套场景。未知程序/基础设施/处理错误不会伪装成清晰度重抽，会明确停下。原canonical data仍只在1000组完整通过后发布。活动生产拒绝变更、原场景日志/种子认证、新seed与固定配额和journal完整性检查已通过；全量补采尚在运行。16740帧是首轮完整规划帧数，后续重规划可能改变总帧数，最终以publication实际计数为准。

后台协调程序为 `/tmp/rvwm_speed3_finish.py`，精确源码与SHA存于暂存批次 `reports/pipeline_execution.json`，PID写入 `pipeline_status.json`。它是本次已授权任务的执行器，不是新的训练/采集入口。不要重复启动已运行任务、改动冻结生产源码或伪改manifest以恢复不兼容任务。发生质量失败会保留失败证据且不发布不完整批次；检查状态和日志后再修复。

## 现有1000组的已完成处理状态

2026-11-20 13:16:12（北京时间）全批双谱合图任务已正式完成：`echo_processing/reports/paired_spectra_replot/status.json=complete`，`integrity_passed=true`、`quality_passed=true`。1000组/51450帧共有154350张逐帧PNG、102900份NPZ、132025个Hann候选，文件、来源及原IQ哈希全部通过完整校验。独立validator与analyzer均确认观察机51450/51450帧满足物理位置5m和循环多普勒10Hz门槛，1000组0失败。旧矩形窗141帧失败属于下方历史记录，不是当前Hann批次的结论。

每帧当前保存3图：Hann检测三维全景＋群局部双视图、带检测点的1×2 Hann RA/RE、无检测点且无legend的1×2矩形窗RA/RE；不再保存RD/AE合图或独立RA、RE单图。两份各14键NPZ分别记录矩形与Hann谱及实际窗向量。主检测使用`legacy_hann_fft_bartlett_v1`，沿用原频率/脉冲/阵列Y periodic Hann＋阵列Z矩形窗，不能写成四轴Hann；低层estimator默认矩形窗与RVWM训练窗口保持不变。

正式证据：[本批状态](../echo_processing/reports/paired_spectra_replot/status.json)、[完整产物校验](../echo_processing/reports/paired_spectra_replot/results_validation.json)、[观察机分析](../echo_processing/reports/paired_spectra_replot/observer_detection_analysis.json)。样例：[Hann三维图](../echo_processing/results/episode_000001/plots/frame_00000_fft_targets_3d.png)、[Hann RA/RE合图](../echo_processing/results/episode_000001/plots/frame_00000_fft_ra_re_hann.png)、[无窗RA/RE合图](../echo_processing/results/episode_000001/plots/frame_00000_fft_ra_re.png)。旧canonical结果完整保留在`echo_processing/reports/paired_spectra_replot/archive/results/`；先前历史事务和source证书保持原身份。

本轮核验后的同IQ缓存全部命中，重复FFT/寻峰累计耗时0，主Hann结果已按当前标签重新后验评价。绘图`elapsed_s=1029.817`秒；64路验证的747.8秒旧尝试存证后，受控迁移为4路，完整验证阶段墙钟1279.202秒、分析阶段10.263秒。整轮从最初`started_unix`至`finished_unix`为3150.930秒（含旧尝试），不是从恢复时间起算。迁移记录为本job的`validation_concurrency.json`及`archive/validation_workers_64/`，科学源码、原门槛和全字节检查范围未改。自有协调器1100318已完成，无需resume或重复启动。

本轮没有重采图像、重新生成IQ或修改标签/站位/训练窗口。中心修正后的数据仍为1000组/51450帧：998组沿用原RGB/depth和轨迹，仅此前65重采49帧/GPU4、669重采51帧/GPU2；这些历史数据生成记录不由本次绘图重标。

## 历史：全无窗与单帧展示调整

2026-11-19 23:19全链无窗处理完成1000组/51450帧，205800张PNG、51450份NPZ、684719个候选；完整性通过，矩形窗检测QC为51309帧通过、141帧未通过（126位置、15多普勒），899组全帧通过、101组含失败。历史证据保留在`echo_processing/reports/unwindowed_reprocessing/`，当时状态为`complete_with_quality_failures`，不能混用作当前Hann结果。该轮绘图1796.18秒、校验865.50秒、分析14.85秒，总墙钟约45分12秒。

随后e1/f0曾独立发布5图布局`hann_detection_rectangular_spectra_v1`，真实Hann得到3个候选，整组53帧/213PNG及1份补充Hann NPZ复验通过；审计保留在`echo_processing/reports/unwindowed_reprocessing/frame_00000_windowed_layout.json`。当前全批3图布局已取代这项单帧例外，旧证据保留。

## 历史：中心修正与先前展示方案

2026-11-19 20:45的中心修正批次已完成数据生成及当时的Hann检测验收：1000组/51450帧，205800张PNG和51450份NPZ；观察机在该历史检测器下51450/51450帧通过。该轮FFT、独立结果校验与观察机分析分别耗时4521.84s、666.70s、4.80s，证据见 `regression_summary.json.latest_reference_center_dataset_correction`。当时“检测Hann、展示单独无窗、detector_保留旧谱”的方案随后曾改为全链无窗，并最终由当前双谱合图方案取代；旧源码、旧结果和验收记录按原身份保留。以下条目均描述历史过程。

2026-11-19 本轮数据集修正：用户明确选择保留全部原RGB/depth和实际轨迹，只修正中心派生标签并重新生成IQ；允许几何中心真实跟距偏离旧Actor点冻结距离。新增显式--correct-reference-centers入口，独立批次reports/build_000001_1000_reference_center_v1；先staging修正及全帧RF预验收，原站失败仅换地面AGL10固定站，之后可恢复归档canonical旧plans/data/FFT并发布新标签，原source job及更早rebuild_archive保持原路径。旧图像按原字节复用，不启动UE。旧目标实际四元数未保存，朝向明确来自原计划固定yaw；不冒称实际读回。1000组/51454帧旧清单和phase receipts只读认证通过，UAV19/e300实际新中心原站前5帧全部失败，换站20.410秒后42帧原CPU全帧mixed FFT通过；20型号/1031帧真实图像复验和18项兼容/篡改检查全通过，UAV19/e300重新生成42帧actual IQ并由正式process_echoes完成42/42帧观察机终验。正式六卡修正先由PID244545完成1000组staging；首次RF因source_echo_config.station_defaults为空、换站读取auto_margin_m抛KeyError自动中断，canonical原数据未动。单文件5行修复仅从原站继承冻结200/50，真实空默认e4(40帧)/e5(67帧)CPU全帧及5项优先序检查通过；21份旧源码/状态/日志/round证据及1000staging/source哈希核对后，显式source_transitions/search_defaults_restore_v1切换implementation并从fresh RF轮恢复，设备/种子/轨迹/验收不变，无旧checkpoint/cert复用。新协调器PID259354，15:01已有8份RFready(1换站)、8组预算耗尽排队继续，六worker运行；还未生成新全批IQ。注意prepare阶段status.error暂保留旧失败文本，status=running+当前heartbeat/新RFready证明已恢复，不能将旧error当作新故障；正式后阶段会清旧error。随后仍须全1000RF预验收→归档发布→16CPU全图复验→新IQ/FFT终验。当前尚未完成新1000组；实时状态以新批次status.json为准。

2026-11-19 用户明确选择“只排除桨叶，保留机身和机臂”统一几何参考：20款中心已冻结到configs/uav_reference_centers.json（non_blade_mesh_aabb_v1，资产局部UE米、Z向上，scale1），使用保留几何AABB中点，保留电机/桨毂/护圈/起落架。选择证据及原始面掩码位于assets/uav_reference_centers/；8款从原始完整拓扑组件恢复桨毂，UAV6叶根无唯一语义边界但真实机械桨毂/电机保留，中心对该边界严格不敏感；UAV18原始无桨叶。新plan_asset_spec/metadata冻结selected asset偏移、完整mesh相对新center半径及表/源mesh/selection SHA。采集spawn/set Actor时减去旋转缩放后的偏移，完整四元数回读后加回偏移，保存actor_origins_ned/orientations_wxyz，positions_ned/projected_uv/RF共同使用center；不改pak或删除渲染桨叶，不缩小完整外形避障/FOV包络。验收重算Actor→center关系，直接混合生产和规划证书记录新参考；缓存命中前校验表SHA，长驻source guard纳入helper，表按exact bytes冻结并在整批事务中不重写。无target_reference的旧metadata严格保持Actor-origin，不读新表，不静默转换已有1000组。900次模拟Actor回读+100个独立完整姿态帧、20型号真实旧plan/frame读取、源几何/完整包络与篡改拒绝检查通过；同一规范位置的真实RF合成complex IQ逐字节不变，原3 RF核心SHA保持。未启动新仿真或生产，未重写旧数据；不能称已完成新中心批量采集。证据复用regression_summary.json.latest_non_blade_reference_unification；CSV/对照图/验证摘要在rvwm/results/module_example_20261118/uav_non_blade_reference_*及uav_non_blade_reference_centers.*。

2026-11-19 用户要求检查20款无人机三维参考点是否居中：已只读核对生产City10基础pak内UAV1–UAV20全部40个uasset/uexp条目SHA，与原始mesh_buffer_manifest及City10 audit完全一致；从原始顶点计算局部AABB中心及表面积中心，未启动仿真、未修改资产/生产数据/代码。当前标签与RF使用simGetObjectPose的Actor/模型原点，采集没有逐型号中心平移；默认缩放3。按三维网格AABB中心定义，20款在1mm容差下均不重合，偏移2.47–80.98cm，最大UAV19；UAV5和UAV7原点分别低于整个网格最低点4.65cm和2.87cm（scale3）。这不代表数据标签与IQ不一致，但框中心不必对应回波参考点，会影响精细视觉/RF融合。物理质心及电磁散射中心未由这些几何数据推定。逐项JSON/CSV和20款俯视/侧视图保存rvwm/results/module_example_20261118/uav_reference_origin_audit.*；完整原包验证证据持久复用regression_summary.json.latest_uav_reference_origin_audit。不能只改现有标签中心而保留原IQ，若以后改参考定义须统一处理全部几何与信号。

## 历史：旧1000组规划/采集/回波补齐记录（2026-11-17；此后FFT已完成）

首轮最终987组回波通过、13组真实含噪距离峰失败；自动重建PID2441521在首组108归档完成后因v9历史被v10续跑校验拒绝而中断。用户明确要求修复并补齐1000组。最终22:06已实际核实plan/capture/echo三阶段各1000通过、0失败，共51454帧；13组重建全部通过，完整spec/seed保留。原987成功组5922份关键文件SHA全部不变。当前协调器2534697正在全批FFT（child2543048），看护2535311仍watching；此时仅核心数据生成已补齐，FFT/最终观察机全帧质量检查尚未完成，不能称整个数据集终验通过。core_completion证据写rebuild_source_fix.json及regression_summary.json.latest_failed_rebuild_compatibility_fix。仅修改planning_guidance.py/group_planner.py：checked_attempt_checkpoint增加仅供归档证据调用的版本参数，按原v9 schema核验旧记录；load_rebuild_context交叉核对plan/report版本及checkpoint seed，保留旧SHA和全部原数据，不改历史版本号、不恢复旧游标。当前v10正常续跑继续拒绝v9，未知版本/校验和/种子篡改拒绝。

13份真实失败证据全部通过（12份v9、960为v10），108归档context读取通过；保存987成功组5922份计划/采集/回波清单/receipt原SHA。原始测试/tmp/cgt_rebuild_repair_73z9o1c_；持久审计reports/build_000001_1000/rebuild_source_fix.json，旧源码/状态/保护清单保存在episode_000108/generations/generation_0001/archive/rebuild_source_fix/。RF/检测器/回波IO源码不变，继续每GPU1常驻回波进程、8帧写盘、2个预校验worker。批次implementation_identity保留首轮身份，新重建上下文和规划断点记录本次实际源码；本次合法入口是原--rebuild-failed白名单，而非重跑旧--rebuild-all事务。

首个恢复PID2508139完成归档后重新规划通过5组（142/334/525/716/981），其余8组陷入旧station-first重建，数十万次几何尝试仍低命中。已安全停止该协调器和看护2509370，修复group_planner.py/joint_station_search.py：重建接入现有路线优先选站，每个拟接受站仍执行原_pose_precision_preflight和全帧正式验收；失败对检查在选站后用完整路线SHA与物理站位/heading比较，不受proposal诊断字段变化影响。原数学、验收和位姿预检函数AST不变，resolve_joint_station只移除搜索前必须预定站点的限制，最终仍单站整组固定。常规与重建均不得续跑旧station-first控制器游标。

真实独立验证：972使用原seed/spec/GPU，54.783秒、5条路线通过42帧全部验收、前5帧原群门槛及原位姿精度预检。108首轮8路线42.721秒、继续24路线82.964秒均未过验收，作为真实未通过证据保留，不冒称成功；搜索几何尝试仅数百次，较旧重建数十万次明显减少。负向检查覆盖重复失败物理组合（即使诊断字段改变仍拒绝）、旧控制器恢复拒绝、repair_policy透传。所有测试/tmp/cgt_rebuild_repair_73z9o1c_。

8组未完成search原位改名为各generation_0001/search_before_route_first_v1，原内容逐文件SHA及旧新源码归档映射写rebuild_source_fix.json.route_first_transition；新空search不继承旧候选/RNG，仍同seed/spec/GPU。全部累计timing保留，历史文件路径映射参见审计；5份新成功计划保留原SHA。现协调器PID2525766，原--resume-rebuild --rebuild-failed 108,142,147,161,334,525,578,716,829,948,960,972,981，其余all/CUDA/GPU0–5/每卡2规划worker/60000尝试/8轮/24候选/120FPS参数不变。完成看护脚本仍/tmp/cgt_echo_opt_zmov6mb9/complete_batch.py，实际PID看completion_watch.json，未知错误停止留证。继续规划→采集→回波→全批FFT/验证；运行源码冻结，进度以status.json为准，不能提前称1000组完成。

截至21:55，路线优先重建完成全部1000计划。随后13组采集被prepare_echo_config误判RF变化挡住：master为原简写observer policy，计划配置展开默认值/geometry，实际物理设置一致。已只改build_dataset.py：首先认证原master raw hash等于历史context，再对两侧展开同一observer policy比较；不重写旧context哈希，真实带宽/噪声/seed/观察机阈值/几何risk_count/range门槛变化均拒绝，13份真实配置测试通过。所有13份新计划SHA保存，旧源码归档和测试写rebuild_source_fix.json.config_representation_fix。现协调器PID2534697，原白名单--resume-rebuild恢复采集→回波→FFT，不重新规划。之前2525766及其看护已退出，最新状态以status.json为准。

用户随后要求检查数据质量：已完成全1000组/51454帧清单、收据与来源哈希、文件数量/尺寸、逐帧标签/速度/时间戳/基站/规格审计，0结构错误、旧图像验证报告0警告；25组75帧IQ实读哈希/shape/dtype/finite及RGB/depth解码通过，339/871/108/960共221帧重新图像验证通过。发现339f0和871f0各一个目标仅3像素<4，均approach且标签正确all_visible=false，当前跟踪强制全可见规则不拒绝它们；30962跟踪帧全部可见。深度饱和值占全像素28.154%，65535需mask，单位0.01m；队形line249/grid163/staggered_3d197/ring194/v197，非均衡训练集。当前抽查已输出7525帧FFT观察机全通过，无最终完整FFT证书。详细结果复用regression_summary.json.latest_dataset_quality_audit；未修改生产数据/代码，原FFT继续。

用户要求修复检查发现的问题，已修复RVWM消费端：data.py依据明确v1/v2 schema判断混合IQ（新版正式echoes目录也包含观察机），使用capture来源哈希并校验direct-v2帧清单SHA；world_training.py及vision_train.py的视觉匹配尊重targets.visible，阈值来自采集metadata（旧数据缺省4），保留全部目标物理状态/ID及连续帧。原depth_io已经将厘米转米并mask 0/65535；原物理时间1秒及按source-group划分已经正确。原始1000组数据、生产/FFT源码、已训练权重和历史实验配置均未改；README明确旧归档实验与本次新批次的区别，没有自动迁移或重训。现有test_data_vision补回归，连同window_localization/fusion_training/world_model共56测试通过；全1000组51454帧通过新版适配器来源/清单校验，真实339/871/108/1/1000样本通过IQ读取、混合标志、物理dt、深度mask，339/871低可见成员不参与视觉正匹配。划分795/107/98完整互斥。最新抽查14450份已输出FFT结果全部观察机检查通过，终验仍待全量完成。证据复用regression_summary.json.latest_dataset_consumer_quality_fix，原始验证/tmp/cgt_dataset_consumer_fix_validation.json。

## 前阶段：回波IO流水线优化部署（2026-11-17 19:32）

用户要求实现回波全阶段优化及每GPU多worker评估；已完成实现、真实同输入对照、故障恢复检查并恢复原授权批次。协调器PID2365211，echo_runtime_restart.json事务1794914532466652769 active；旧PID2215386已在173组回波通过时安全停止。全1000计划和采集通过（51464帧）保持，19:31回波284通过/4失败/712待完成，实时以reports/build_000001_1000/status.json为准，不能称数据集全部完成。已复核1000份计划、2000份采集metadata/frames及旧173组回波346份metadata/frames SHA全部不变，现有源码与事务身份一致。

仅修改generate_observer_echoes.py、build_dataset_parallel.py、echo_processing/scripts/process_echoes.py。GPU0–5各1个常驻回波进程，同进程生成和完整IQ回读校验；后台2个CPU进程预校验后续组图像并检查输入身份；异步有界写盘队列默认每8帧提交，仍逐IQ文件fsync，再提交manifest/metadata，同盘批提交锁减少交叉寻道。只缓存几何准备和未变输入，完整IQ重读/哈希/数值及原验收保留，损坏文件不覆盖；中断临时文件归档，持久孤儿IQ按哈希恢复。原RF数学、噪声、检测器和阈值不改。FFT计算与绘图/压缩分别有界进程池，原NPZ/PNG/检测/评价仍全部输出。

同12组、同原GPU亲和、实际数据盘的生成＋完整回读对照：旧版93.432982秒，新版50.330893秒，墙钟减少46.13%，约1.856倍稳态吞吐；新版常驻服务在计时前预热，不含图像验证和后续FFT，不能直接外推1000组全链路。全部IQ SHA及标签逐字节一致。每卡1→2→1进程对照61.217/60.297/59.044秒（最终准备缓存前），2个无稳定收益，生产维持1个；支持--echo-workers-per-gpu 1|2。53帧完整FFT对照全部检测、评价、谱和图片一致，正式结果验证通过；旧13.856/新13.791秒，无明显FFT提速证据。故障注入覆盖写盘/清单/metadata中断、恢复、坏IQ拒绝、来源漂移、旧provenance认证与事务幂等；真实图像预校验及缓存失效/符号链接防护通过。

生产参数保留原all/rebuild-all、GPU0–5、每卡2规划worker、render-max-fps120、processing-workers16、max-scenario-resamples=-1；新增--persistent-echo --echo-workers-per-gpu 1 --echo-write-batch-frames 8 --echo-validation-workers 2。本次显式--echo-runtime-baseline /tmp/cgt_echo_opt_zmov6mb9/baseline仅允许上述3文件非数值改动，并归档旧源码/身份/收据；旧成功回波保留原来源指纹，不伪装新版。常规同源码续跑省略echo-runtime-baseline，不重复启动协调器；运行时不编辑Python源码。

原失败108(frame3)、142/147/161(frame0)均实际含噪距离双峰验收失败，已通过原Builder.preflight_rebuild只读预检。已启动本批次完成看护PID2370756，脚本/tmp/cgt_echo_opt_zmov6mb9/complete_batch.py，状态/日志位于reports/build_000001_1000/completion_watch.json/.log。当前轮自然结束且所有组完成回波尝试后，仅对支持的range-gate失败启动原--rebuild-failed白名单完整链路重建，保留冻结规格/GPU和失败证据、成功组不改；重复直到补齐或出现须诊断的问题，再由原协调器执行FFT/验证/分析。不能将failed/skipped计为完成。看护遇用户中断、源码变化、未知失败、计划/采集不全会停下；后处理观察机FFT失败不在自动白名单内，需要实际诊断。用户若要求停止批次，需同时停止看护和协调器，避免后续重启；保留/tmp/cgt_echo_opt_zmov6mb9及脚本至任务完成。

证据汇总复用reports/planning_site_optimization/regression_summary.json.latest_echo_pipeline_optimization；真实配对、故障检查、源基线在/tmp/cgt_echo_opt_zmov6mb9。生产事务已持久归档旧源码；测试在报告目录下的.echo_benchmark_*和.echo_baseline_*独立数据已核实后清理，正式数据不删。timing.json中validate.duration_seconds为前台等待，prefetch_cpu_stage_seconds为后台真实校验执行，两者不能混为一项提速；echo/verify_echo记录常驻child PID和真实每次时间。

## 前阶段：RPC修复与1000组采集完成（2026-11-17）

用户明确要求解决RPC阻塞并参考/data7/ysq/Worldmodel。只读核查：Worldmodel trajectory_executor.py:550通过t.MaxFPS限制离屏渲染，get_fresh_camera_images短暂unpause取图再pause；run_ablation.sh默认fresh_frame/60FPS/1render-frame。我们保留3tick、ClockSpeed1、物理帧间隔1秒及暂停状态下paired两次取图，不搬用可能破坏三模态同时间戳的fresh_frame，不修改Worldmodel工程。

实际部署源码仅collect_group.py/run_batch.py/build_dataset_parallel.py：默认render_max_fps120，可显式1–120；原样透传同步RPC返回与异常，metadata记录setup/frames/finalize/cleanup各阶段、不同图像请求的次数、失败、总时长、p50/p95/max、超过0.5/1秒的次数（不含异步位姿请求）。帧率设置必须在prepare的初始advance(3)之后：实测UE启动-ExecCmds延迟到首tick执行，若在构造函数设置，会被覆盖回30。修复后UE日志明确先30后120，metadata标记render_cap_application=after_initial_engine_ticks。不能再把仅发送成功但被覆盖的值称为已生效。

两份冻结计划170(51帧)、239(55帧)分别做30→60→120→30完整采集和原验证，8/8通过。30前后均值67.917600/42.947873秒，120为41.941829/21.100116秒；合计110.865473→63.041944秒减少43.14%，只是单卡两例，不外推全批。实际目标/观察机位姿及动作逐值完全一致，三模态timestamp skew全0。最终修复后正式run_batch入口又完整采集51帧、原验证0错误0警告，并断言UE最后帧率为120。RGB/分割RPC仍有秒级长尾，不能宣称彻底消除所有阻塞。控制测试通过：RPC结果和异常透传/计时、审计幂等、第二代事务链、计划篡改拒绝、RF变更拒绝。

采集完成时的协调器PID2215386（现已由上节2365211接替），capture_runtime_restart.json事务1794907278832509637 active，保留1000计划、390已通过采集；上代事务1794906983686065249及旧源码已链式归档。原2131812在389通过时停止，2208462短暂恢复期间只补验收已有旧episode_000389，使通过数变390；没有完整生产组使用错误帧率标记。随后停机修正启动时序再恢复。所有初始1000计划和389已完成采集metadata/frames共1778指纹再次一致。新阶段6路UE日志都核实120生效，后续新组已有RPC计时和原验收通过。18:31采集1000/1000全部验收通过，无缺组；原390组保留，新版本完成610组，共51464帧。新版本采集阶段墙钟4169.566245秒（六路并行，包含验收及失败重试）；610组含启动及失败尝试的采集worker累计22528.615901秒，均摊36.932157秒/成功组。排除各GPU首次启动6组后的604组，成功尝试平均36.556489秒，计入失败重试后均摊36.636599秒；验收平均3.412348秒。历史并非零失败尝试：episode_000421曾Engine render ticks did not finish，耗时48.386429秒，原计划重试44.894922秒通过。episode_000904采集46.484772秒、验收3.672188秒通过。全部610份新metadata均有120FPS时序标记与RPC统计；1778份原保留指纹仍一致。不同生产组不能当严格配对提速，RPC秒级长尾仍存在。当时已自动转六路CUDA混合回波，随后发现实际含噪距离双峰失败；后续回波优化部署与失败组重建安排见上节，不能把仅调查阶段的状态当作当前状态。完整汇总复用regression_summary.json.latest_capture_rpc_runtime_fix.production_capture_completion。

采集源码升级必须显式--rebuild-all --phase all/capture --capture-runtime-baseline <旧源码快照>，仅允许以上3文件改变并要求全部计划已有通过收据；既有完成采集关键输入核对，旧状态、源码、事务先落盘再提交新身份，支持幂等和多代。不得用它改变规划、验收或RF源码。正常同源码续跑可不带capture-runtime-baseline；不能再对本批使用旧planning-restart标志混回旧代码身份。原max-scenario-resamples=-1继续有效。

基线/原始测试均在/tmp/cgt_rpc_fix_jdaots8f：baseline为原2131812源码，startup_baseline为首次采集升级源码；probe_results.json/paired_summary.json保存8组对照，integration_startup_fixed保存最终CLI验收，retained_fingerprints.json为初始保留指纹。生产事务内持久保存旧源码，不依赖临时目录。摘要复用reports/planning_site_optimization/regression_summary.json.latest_capture_rpc_runtime_fix。当前原1000组继续运行回波，不再请求已授权恢复权限，不重复启动协调器。

## 前阶段：修正为必须补齐1000组，移除整组重抽总次数上限（2026-11-17）

用户明确纠正“失败后要生成一组成功的，我要1000组，不能少生成一组”。原v24把max-scenario-resamples=4当作终止整组的默认值不符合该要求，已修正默认值为-1。每套场景仍最多10000次几何提案或8条完整路线，耗尽就换确定性新seed/spec并排同GPU队列尾，直到该编号通过；RF/地图/FOV/含噪及CPU全帧验收不变。非负有限总次数仅保留作显式诊断选项，生产1000组使用-1。计划总数未满请求数量时不进入缩减数量的数据生产；程序错误仍如实停机，不能冒充随机搜索失败或伪造通过。

上一代2102255已实际完成规划阶段：原剩余45组通过44组，904在原场景+4次重抽后耗尽，故999通过/1失败。该阶段墙钟552.980090秒；106次尝试累计3682.888449 worker秒，45组平均81.841966秒，44个成功组含其失败重试平均80.539214秒。随后采集曾继续到59组。现在已核对归属并SIGINT该协调器，保存999份成功计划和59组完成采集，受控新源码重启仅处理904。用户已有恢复原批次明确批准，并再次要求补齐1000；不再次请求同一权限。

代码只修正planning_resampling.py与build_dataset_parallel.py：支持-1无整组上限；有限journal可保留单套预算、原子记录旧journal SHA/旧新policy后升级，验证旧终止报告的episode/seed/完整spec并直接抽下一代，避免再跑904已失败的第4代。升级和新抽样同一次原子提交，重复调用不再次抽样。旧0..4代原样保留；测试验证可继续到第9代、不改变单套计算上限、错误报告拒绝、恢复幂等，原队列1,2,1、公平排队和已发布输出保护回归通过。新增计划阶段数量屏障与清除已通过组的旧exhausted状态。

恢复事务另修复正常采集推进的误拦截：旧事务快照的4组部分采集（32/34/35/36）已由原生产归档并成功重采。恢复时只在同组自有重采标记晚于旧激活时间、原metadata证明未完成、同一归档内全部旧文件逐字节指纹匹配时接受路径迁移；不认可替换已完成采集，也不把归档证明视为新采集验收。新事务保存归档路径和全部指纹，旧事务不改写。378份旧文件全数核对通过；伪造/篡改归档和替换完成采集拒绝测试通过，证据archive_validation.json。

基线及验证位于/tmp/planning_complete_v_bblduv，baseline与旧2102255源码身份逐项一致；limit_validation.json记录真实904五代journal扩展验证，retained_plans.json保存999计划SHA。恢复命令使用原all/rebuild-all/GPU0–5/每卡2规划worker参数，fresh --restart-unfinished-planning --planning-restart-baseline /tmp/planning_complete_v_bblduv/baseline，明确--max-scenario-resamples -1。最新运行PID和事务以status.json/planning_restart.json为准；只运行一个协调器，计划/采集/IQ没有全部验收前不能称1000组完成。原实时进度汇报请求继续有效，当前优先补齐904。

实际恢复已成功：协调器PID2131812，事务1794902912635782718，保留999计划、仅904重启。904直接第5次重抽通过，49帧，本次进程计时34.050955秒（规划内核26.418049秒）；原0..4代保持原字节。规划1000/1000通过、0失败，采集阶段已恢复6个GPU worker，进入采集时已通过59组，回波尚未开始。999份原计划SHA再次全部一致。v24处理的45个原难例最终45/45通过，107次尝试累计3716.939404 worker秒，含失败重抽平均82.598653秒/组；904六套场景累计173.213998秒。该均值不是从头随机1000组平均。补齐阶段墙钟61.641497秒，包括恢复收据调度；恢复事务检查时间另计。

注意status.json中904的旧planning_scenario_generation/seed是失败记录合并残留（4），成功证据以plans/episode_000904.json metadata.planning_resampling、planning_resampling.json和timing.json为准（5）；已通过状态和计数正确。不要为修正展示字段在运行中改Python来源合同。capture中旧blocked标记会在相应编号正式调度后刷新。

采集RPC瓶颈已按用户要求做真实只读采样（2026-11-17 16:50–16:53）：临时py-spy0.4.3位于/tmp/cgt_capture_rpc_profile_tools；两轮各25秒、100Hz、--idle --nonblocking，覆盖10个collector，其中9组有正式帧样本。只计MainThread及collect第443–520行，排除tqdm监视线程/预热/收尾；15916有效采样点，所有profile errors=0。RPC事件poll等待占86.033%，两轮分别85.789%/86.184%。互斥调用链占比：RGB+分割RPC30.724%、深度RPC29.254%、推进渲染17.058%、目标设置/回读12.126%、RGB PNG4.090%、深度PNG2.224%、标签1.062%、其它约3.46%。等待栈为msgpackrpc.Future.get/join→Tornado IOLoop→poll（已核对安装源码863行）；这些是采样占比，不能解释成精确函数计时，也不能从客户端栈进一步断言网络慢或UE内部哪项最慢。未改生产源码/未重启场景；16:53生产326采集通过、0失败。原始栈及解析/tmp/cgt_rpc_profile_4xx4tfuw，持久摘要复用reports/planning_site_optimization/regression_summary.json.latest_capture_rpc_profile。后续优化优先验证图像请求和游戏线程同步，不应把PNG当首要瓶颈。

AirSim #3333 评论827894198已核查：当前生产解释器/data7/ysq/GroupTargets/.venv/bin/python实际加载ysq_eval环境msgpack1.1.2，msgpack-rpc-python0.4，AirSim1.8.1；RPC BaseSocket实例的Packer/Unpacker均为msgpack._cmsgpack，5个当时运行collector的/proc/maps均有原生.so，无MSGPACK_PUREPYTHON覆盖，前述采样无msgpack/fallback.py。评论所述旧msgpack纯Python回退不适用。1280×720浮点深度合成RPC报文离线解码3次中位：原生0.029641秒，强制fallback1.817703秒（约61.32倍，仅解码微基准，不是采集加速）；全部解码值一致。无需为该issue卸载/升级运行环境。证据同目录msgpack_check.json/msgpack_live_modules.json，持久摘要regression_summary.json.latest_capture_msgpack_issue3333_check。

## v24初次上线与有限重抽验证（历史：2026-11-17）

用户要求实现几何可辨识规划优化，并在达到一定计算次数仍失败时重新生成该组场景；随后明确回复“批准恢复原批次”。这项最新授权允许对尚未发布计划、没有采集/IQ的组，在预算耗尽后用新种子重抽完整scenario_spec，覆盖旧的跨所有重试冻结规格限制。已通过计划/站点、采集/IQ继续保护；同一代内部冻结，正式质量验收不变。初次恢复请求曾被自动审批拒绝（认为实现请求未涵盖1000组生产执行）；收到用户明确批准后才重新启动，没有绕过拒绝。

本轮发现旧v22协调器2072925仍在运行，不能沿用此前“940份计划且暂停”的旧记录。本次源码变更期间，旧协调器若继续旧游标会被来源合同拒绝；这些失败证据及耗时保留。已核实归属后对该协调器发送SIGINT，由其现有逻辑停止自有子进程/场景；停止时955份计划通过、45规划失败/未完成、28组采集通过。既有计划没有被本轮改写。新受控恢复协调器PID2102255，事务1794901269755606754，保留955计划并重启45未完成搜索；启动采用原all/rebuild-all范围、GPU0–5亲和、每卡2个规划worker。事务已active，12个规划worker运行，生产审计核对47条新命令均满足10000几何/8路线预算，955份保留计划SHA全部一致。审计快照规划960通过/40待完成、采集28通过；40份新journal中31组已触发重抽（其中2组进入第2次重抽），真实CUDA后端记录齐全。最新进度以status.json为准；不得把“已恢复运行”称为1000组完成。

实现改动5份Python：joint_station_search.py增加观察机全程最差分离裕量＋群前5帧距离分簇支持度联合筛选；新planning_resampling.py负责确定性重抽与校验原子journal；build_dataset_parallel.py接入预算/公平排队/重抽/恢复和已发布输出保护；group_planner.py保存并验证重抽来源；build_dataset.py累计所有代的失败/成功时间并显示重抽数。原RF三核心、planning_range_fast、observer_detectability及正式检测器均未改。新几何参数是源码版本化默认值，configs/planning_search.json恢复原字节，实际生效参数与已测版本逐项完全相同，原整批配置合同仍匹配。

- 单路线最多96个几何优选＋24个原提案探索候选，局部最多96提案；低分局部提案每8次保留一次探索。观察机与每个成员使用距离、循环Doppler、方向余弦及原窗函数尺度；群前5帧使用距离分簇间隙、簇宽及成员权重。近似几何不证明不可行，不替代原群谱与原CPU全帧mixed FFT验收，原每路线8个mixed候选上限保留。
- 默认 `--scenario-geometry-attempts 10000 --scenario-route-candidates 8 --max-scenario-resamples 4`。每套场景任一预算耗尽即换代；原场景＋4次替换全部耗尽则记失败并继续其它组。原attempts/radar-candidates/planning-rounds还可收紧上限。重抽后释放claim、放回同GPU队列尾部；测试执行顺序1,2,1。原seed/episode/代数确定新seed，重新抽完整规格而非只调整站点。预算条件下成功样本分布不能冒称未筛选均匀分布。
- `reports/build_*/episode_*/planning_resampling.json`保存每代完整spec/seed、耗尽报告及指纹；新搜索放在当前search下resample_001等目录。所有旧证据留存，重复启动复用同代；程序错误/OOM和未提交尝试不触发重抽，已提交最后断点达到上限可恢复换代。实际采集失败重建继续原冻结spec机制。`max-scenario-resamples=0`关闭重抽但仍执行单代上限。

最终在旧协调器停止后的GPU4顺序配对，冻结e17/e54、同seed及10000几何/8路线预算：v22基线累计90.285220秒，v24累计57.697105秒（观测减少36.09%，包含失败）。e17两者仍预算耗尽，46.269318→29.198873秒；e54两者通过，44.015902→28.498232秒，mixed候选33→1，新47帧完整CPU参考通过。仅2样本，不外推整批成功率或墙钟。初版仅按观察机筛选导致e54退化为失败已否决，原始失败结果仍存报告；最终版加入群距离分簇支持度和真实探索配额后通过。

真实Worker调度／真实地图／真实CUDA e17完整换代：第0代8路线耗尽约31.26秒，第1代新seed1822646017851071264约29.31秒通过，55帧原CPU全帧证书；重复启动复用计划原字节。timing账本2条累计60.559978秒，其中失败31.253708秒，无清零。另用真实规划CLI强制1次几何预算，连续3代均耗尽，重抽2次后明确停止；校验预算截断、坏journal拒绝、已发布输出保护、错误不重抽、提交断点恢复、队列公平性、低分探索保留及整体平移不变性。隔离验证不包含新的AirSim采集，实际生产采集/IQ仍须原验收。

证据复用 `reports/planning_site_optimization/regression_summary.json -> latest_bounded_geometry_resampling`；临时验证与基线 `/tmp/planning_bounded_h3v5cbq3`，最终源码指纹final_source_identity.json，配对final_paired_summary.json，换代integration_29ajjqd3。受控事务会把v22旧源码复制到生产planning_restarts/1794901269755606754/baseline，后续同源码恢复不依赖/tmp。算法升级使用fresh --restart-unfinished-planning，不使用--preserve-planning-cursors。恢复命令沿用原all/rebuild-all参数并明确加上上述三个预算参数；不要并发启动第二个协调器。

## v19朝向与选站修复（历史：2026-11-17，部署时未完成68组）

用户要求处理规划缓慢问题，本轮已实现、验证并恢复正式六卡批次。协调器PID1964020，generation=1794893822723821853，事务active、cursor_preservation=false；932份通过计划及原站点保留，68个未完成任务（含原3个终止失败任务）以原完整spec/seed/GPU亲和进入新搜索代。13:38状态为932通过/0失败/68待完成，采集和回波各0，六worker均已执行真实CUDA谱筛；最新状态以reports/build_000001_1000/status.json为准。这是继续构建中的批次，不是1000组已完成。

仅修改3份生产Python：group_planner.py按完整路线选择一个世界固定编队朝向，原中点视向可行则保持，否则按180°及15°网格尝试；缓存中点必要条件、提前全帧纯投影检查，关闭进度时不再逐次格式化。joint_station_search.py增加最多2048行的精确逐帧谱筛缓存，混合FFT失败帧反馈后续检查顺序、种子软排序及原尺度交错，局部站重新评分。build_dataset_parallel.py使不保留游标的算法升级也永久保存旧源码证据。搜索版本route_heading_mixed_feedback_frame_cache_v19_de577a22dd24。原RF核心、噪声种子、正式检测器和全部地图/LOS/全帧验收不变；正式混合FFT仍是CPU，未声称本轮完成其GPU改写。

验证：932计划/48095帧新投影前检0误拒、原朝向全部保持；4个原先朝向必拒任务17/97/295/766通过真实地图完整几何验收，分别1549/124/162/45次提案，几何耗时1.270/0.257/0.141/0.102秒，地图初始化另2.432秒（不含站选/FFT）。500组投影公式对照、四例断点恢复一致、CPU/CUDA缓存逐字段严格相等及强制reference fallback、8站预算/未全帧拒绝和24项恢复事务检查通过。实际生产部署前24792项只读检查通过，全部932计划/68规格/5820旧搜索文件/1000计时账本一致。

正式CUDA CLI固定9例各最多24条路线：e2/e14/e54/e766通过，共192帧完整含噪FFT；e3/e7/e17/e97/e295预算耗尽，无程序异常或超时。e17又从24候选断点正常续到48，仍预算耗尽，不能把几何修复称为整组已合格。样本合计399539次请求帧谱中复用77712次（19.4504%），不是全流程缩时比例。九例墙钟573.132秒，包含失败与初始化；GPU5短缓存核验与e54启动有短暂重叠，不是受控速度对比，也不是1000组成功率。

首次部署命令为原build_dataset_parallel.py --start 1 --count 1000 --phase all --rebuild-all --restart-unfinished-planning --planning-restart-baseline /tmp/planning_repair_tcvpoc4t/baseline --compute-backend cuda --planning-workers 6 --echo-workers 6 --gpus 0,1,2,3,4,5 --processing-workers 16 --attempts 60000 --planning-rounds 8 --radar-candidates 24 --background。此次算法升级不使用--preserve-planning-cursors；相同源码再次恢复仍继续当前代已有正常断点，不再重置。4235份事务证据保存完成，旧38份生产源码已存于reports/build_000001_1000/planning_restarts/1794893822723821853/baseline/scripts，旧报告/断点只留证，不改hash、不重抽规格。

部署后6280项审计全部通过：932原计划与receipt、68规格/GPU、38旧源码、1000旧timing账本及1804条历史attempt保持，六worker实际CUDA调用与新合同正确。详细验证与部署记录复用reports/planning_site_optimization/regression_summary.json -> latest_planning_search_repair。临时核验数据位于/tmp/planning_repair_tcvpoc4t，不把隔离样本计划手工塞入正式目录；正式68组由构建器独立产生并累计所有重试耗时。下一步是观察真实新代通过率/累计耗时，持续使用原正式验收；尚未实现正式混合FFT的GPU化或CPU/GPU队列解耦。

## 上一代配置规模优化（历史：2026-11-17，按原断点继续）

用户已明确要求部署此前验证的配置优化。仅改4个生产Python：echo_config_compat.py按当前组深复制并按文件身份缓存只读master；build_dataset.py在原发布锁内用缓存生成独立组配置；group_planner.py每条候选只处理当前组，成功时保留其它站点；build_dataset_parallel.py初始化不复制全表，并支持此次经过审计的配置优化游标迁移。RF数值源码、谱门槛、地图约束、spec/seed均未改。worker规划输入现为1915字节，原master约65.5MB，发布仍在锁内读取合并完整站表。

当时协调器PID1890955运行，GPU0–5六个规划worker均从旧断点产生新合同和迁移记录；GPU4仍在CPU地图几何提案，尚未到CUDA谱筛，不能称每卡此刻都在FFT。升级时925份通过计划保持字节相同、原925站点和公共RF配置相同；75未完成组完整旧合同均复核通过，候选游标/尝试/RNG/反馈保留。部署后首次观察已新增1组通过，规划926通过/74待完成，采集及回波各0；应以reports/build_000001_1000/status.json实时状态为准。

新planning generation=1794889830090171396，cursor_preservation=true；旧generation1794831400142434870和全部旧证据原样保留。4228份恢复证据已存档完成，旧源码持久保存于reports/build_000001_1000/planning_restarts/1794889830090171396/baseline/scripts。该配置优化代保留原游标，不改写旧checkpoint hash或重抽规格；本次v19另按上节新搜索代处理。此前首次使用--restart-unfinished-planning --preserve-planning-cursors --planning-restart-baseline /home/ysq/.cache/vscode-tmp/config_scope_deploy_mv4c0i3c/baseline；相同源码重复启动保持本代，已激活后不依赖临时baseline。该迁移入口只用于本次经审阅的非数值配置优化，不把四文件白名单解释为未来任意算法变更兼容。

回归：缓存/配置24项加独立33项，真实Builder六发布并发隔离，925凭据全部通过约10.12s，旧选配置3.58–3.61s降到缓存下0.0028–0.0089s。全75旧合同重算通过。CUDA e2/e54全尺寸master入口的航迹/站点/规格/正式验收/无关站表均与原实现一致（33.507/38.620s；不是实际worker精简输入计时）。这两成功例在最后协调器.tmp恢复修正前运行；最终源码e3从旧120候选/5569尝试续到123/5806，所有RNG/决策严格相同，32.852s；修改门槛和无授权旧源码续算在候选前拒绝；再按普通新断点无迁移flag续123→124通过9项。迁移事务10项及Worker恢复4项通过，包括写.tmp中断、重复激活、首次子进程未写checkpoint和已有新checkpoint两路径。

证据复用reports/planning_site_optimization/regression_summary.json的latest_config_scope_deployment。临时验证根/home/ysq/.cache/vscode-tmp/config_scope_deploy_mv4c0i3c；最终CUDA迁移/普通续算/tmp/deploy_config_scope_resume_final_result。原先完整对照36.606→22.342s、55.086→37.078s、失败续3候选84.302→31.201s，样本合计减少48.51%；不是1000组全流程缩时保证。真实困难组通过概率不变，仍需原验收。

## 当前统一混合回波流程（2026-11-16，条件求解优化后1000组六卡规划运行中）

用户最新要求只生成“群目标＋观察机”混合回波，保留全帧观察机可识别性验收，删除group-only存盘代码及重复入口，再按此前1000组范围重建。新流程：联合规划→AirSim采集→直接mixed IQ→一次FFT/最终图→strict validation→fast analysis。新IQ写data/episode_*/echoes，唯一结果echo_processing/results。正式1000组重建已启动，可恢复rename归档1023/1023项全部完成，transaction.status=prepared；旧树位于reports/build_000001_1000/rebuild_archive，canonical目录正在写新计划。现有results_with_observer另获授权的离线周期去重更新已完成，历史证据完整保留在下面章节，不与本次源数据重建混淆。

新运动参数已贯通：初始机体距50–100m、相机跟距15–25m组内固定（冻结前按编队/资产确定FOV可行采样下限）、跟踪长50..100m每5m一档、target/tracking2.5m每帧、nav5m每帧、dt1s。60构造航迹、100编队/资产组合FOV、1000旧spec授权字段迁移、41帧模拟collector和旧49帧兼容测试均过。旧数据按自己的冻结参数解释。

新参数e1真实地图pilot已通过：53帧，初距84.3925375m、camera23.6160605m、导航24步/跟踪28步=70m；正式mixed FFT53/53通过，最大物理位置误差0.27713m。第10条几何候选/15632次提案，含9次失败累计规划56.79s。临时plan=/tmp/new_motion_joint_e1_z3u6c_ea/plans/episode_000001.json。源码清理后backend已对相同geometry/站位/seed全帧重验通过并刷新完整凭据。root随后GPU5完成真实AirSim采集53帧、采集验收零错误/警告，场景已按归属停止。直接CUDA混合生成53帧4.467s、check-only53帧全复用；最终8worker FFT+两图8.392s、独立全量验证106PNG/53NPZ及全部来源哈希通过，实际观察机53/53物理/表观匹配，最大物理误差0.2771145m、循环Doppler0.4522427Hz。fast analyzer真实CLI也通过53/53，临时隐藏报告已移回pilot/reports并清理项目目录。只有一个echoes目录，没有群目标独立IQ。

入口已精简：dataset仅build_dataset.sh/build_dataset.sh（旧独立规划包装已合并）/旧独立采集包装/旧独立回波包装/build_dataset.sh --monitor；processing仅run_processing.sh。已删2个重复dataset sh、旧processing sh、echo_layout、二次station renderer、旧angular/peak诊断modules及ablation CLI。core/fast的group-only存盘main/IO已剥离，保留共享数学。保留函数AST等价，生产尺寸第0/2帧CPU/CUDA清理前后均bitwise一致(maxerr0)；guard更新未放宽。证据/tmp/rf_io_refactor_76nry5pw。原整文件SHA已因删IO变化，不能继续引用历史整文件SHA冻结当前代码。

producer=scripts/generate_observer_echoes.py，MODEL=group_plus_observer_direct_channel_v2，actual-only，必须冻结all-frame policy。内存group noisy complex64+observer clean complex64，只保存mixed，无虚构source IQ文件。group_component_*主字段/source_group_*兼容别名明确in_memory_only。data/.generate.lock共享锁防archive EX rename；每组generation锁防重复。GPU每进程1worker，由builder隔离6卡。旧e350f0数值bitwise一致，临时5帧direct生成/复用/mtime/check-only/orphan恢复/坏文件/legacy与无合同拒绝均通过；这些不是实采。

处理端默认强制mixed及冻结合同；旧group-only输入预检拒绝且不创建输出。一次FFT后直接画现行BS=(0,0,10)双视图，plot_geometry+图SHA进入记录并独立验证，无二次重绘stage。当前20项FFT selfchecks通过（删除了废旧trace guard测试）。静态2PNG/BS坐标验证通过。analyzer只做当前JSON快统计，读取summary来源子目录；旧显式混合58帧统计不变，canonical无IQ文件快统计fixture通过。

Builder仍按全批规划→全批采集→混合IQ/FFT执行。已安全停止上一coordinator742036，停止时45组plan通过、0采集/回波；原45计划和所有旧断点/日志保持。此次修改仅scripts/group_planner.py、joint_station_search.py、build_dataset.py、build_dataset_parallel.py；其余Python源码及RF/FFT/物理验收逐字节未改。原C源码基线保存在/tmp/planning_fundamental_3378pege/baseline，供第二次显式未完成规划restart审计；不能直接用旧source checkpoint伪装兼容。

根本改变为完整地图合法路线先行、真实全路线条件选址；连续全域与近距提案按route seed交替，每路线最多8次正式混合FFT。保留首5帧群谱+原含噪门槛以及全帧观察机5m/10Hz一对一后验验收，所有速度从完整航迹计算。高度候选按原FOV/模型包络反解，初始观察机仍AGL10。旧station-first仅用于显式采集失败重建兼容路径，保留原精度/失败对拒绝。

最终同10份冻结规格、60000地图尝试/24完整路线预算：9/10通过，旧C为3/10通过。新累计worker墙钟771.021974秒（包含唯一失败e3的168.681221秒），中位43.745334秒；e5长尾214.633088秒，其余成功例28.4–99.0秒。新6卡与旧2卡并行度不同，不能拿整批墙钟声称严格倍数提速。测试包含初始化、报告及计划落盘，关闭计划图，不含AirSim采集。所有成功样本均完整正式混合FFT全帧通过，冻结spec逐项一致；实际采集和IQ仍需后续验收。CPU地图隔离对照10/10合法路线仅0.052–1.917秒，说明主要浪费来自耦合搜索/低成功率。证据复用reports/planning_site_optimization/regression_summary.json的latest_fundamental_planning_optimization；私有中间失败方案与原始结果在/tmp/planning_fundamental_3378pege，不能把单独rank或高度实验称为普遍成功。

最终checkpoint已验证：128→256恢复与连续完整state一致（含已提交候选/history），源码漂移及旧controller状态拒绝。多代restart已测动态保留新增通过计划、旧search映射、旧journal SHA链、同代重复flag续跑、两处中断恢复。原45计划通过最终check_existing且字节不变。第二代planning restart已active：restart_id=1794831400142434870，PID=794613，保留45组、955组使用新搜索。GPU0–5各有1个本项目规划worker，已核对真实CUDA进程；当前plan通过数以status.json为准，capture/echo仍为0。原e3临时同源续跑已从candidate24推进到48，但第二预算也耗尽，仍属长尾，不能标记通过。正式恢复状态/PID以reports/build_000001_1000/status.json为准；监测宿主PID需require_escalated。

下面保留历史批次证据，旧脚本名/旧源码冻结要求不作为当前入口或执行规则。

## 现有观察机IQ周期边界修正与结果重算（2026-11-16，已完成）

用户授权用现有混合IQ完整更新全部1000组、51,897帧results_with_observer；本轮没有重建plans/data、航迹、图像或IQ，也未改变标签、metadata和原群results。修正前结果与旧报告已完整归档到 `echo_processing/reports/fft_history/before_periodic_boundary_nms/`，旧产物在其 `results_with_observer/` 子目录，旧报告在其 `reports/` 子目录，`update_transaction.json` 已complete并记录新旧来源、全量回归、报告哈希及源数据保护检查。该结果更新独立于上节仍未启动的联合规划整批生产，不能作为新运动参数或全程物理可辨的验收。

全量FFT和基站重绘session12744已exit0，最终验收session69490已exit0，北京时间2026-11-16 17:02通过。当前正式结果为1000组、51,897帧、103,794张逐帧PNG、51,897份NPZ和126,430个候选。32进程FFT墙钟2192.716秒，32进程基站重绘370.199秒，51,897张三维图全部新画、0复用，基站全部位于全局范围内。`echo_processing/reports/results_with_observer_validation.json` passed=true，核对全部IQ、代码/来源/产物哈希、JSON/JSONL、坐标、评价和CSV一致性。当前无此次重算待处理帧，不重复启动或修改冻结处理源码。

新处理指纹 `b80319d0f202b0b22c198388eca612ef5926aa75b7a58a10f44ade517c21cae1`，新绘图指纹 `85e5ef7d9c40f436e12e5ef0ba438904cdc905d8ada495b9cdd45327a49bbe08`。现行summary位于 `echo_processing/results_with_observer/summary.json`；日志和绘图receipt继续使用 `echo_processing/reports/observer_processing.log`、`observer_validation.log` 与 `station_plots_rendering.json`。原 `reports/observer_pipeline_status.json` 只对应初次混合源生产，不能替代本次新指纹验收。

全帧新旧回归确认：候选141,838→126,430，周期去重抑制15,408个，影响7,628帧。保留候选核心参数恰为旧候选子集，坐标、RD单元、距离、角度、多普勒、功率和残差变化为0，源IQ哈希差异为0，策略/指纹异常为0。逐帧匹配数量全部保持：群成员81,921，观察机表观33,742、物理33,315，全体散射体表观115,663、物理115,236。用户所查e8f31由2候选变1，旧远处P2已合并；保留旧P1参数、群匹配误差2.24918m，观察机仍漏检。候选不等于独立无人机，本次去重没有恢复观察机漏检。

六份既有分析报告已按新来源刷新：`echo_processing/reports/observer_detection_analysis.json/.csv`、`observer_detection_analysis_by_episode.csv`、`observer_detection_comparison.json/.csv`、`observer_detection_perfect_episodes.csv`。全1000组分析来源清单哈希与正式重绘后清单一致；新analysis CSV SHA为 `75aba2c354f9232558b107a114f0fdd6faddee81e0834fe107f7cc684c76cece`。观察机表观匹配33,742/51,897（65.0172457%），漏18,155；物理匹配33,315，漏18,582。导航匹配96.8038%，跟踪43.6929%；全程表观匹配仍104组/5507帧，其中90组物理位置也全帧匹配。新分析仅默认事后统计，阶段诊断status=not_run、stages={}；旧 --diagnose-misses 尚未适配周期去重，不用于新算法。

## 群目标＋观察机回波与旧诊断（历史：修正前批次）

以下生产、重绘和阶段归因是修正前的历史记录，涉及旧检测结果的报告以 `echo_processing/reports/fft_history/before_periodic_boundary_nms/reports/` 为准。现行同名报告已更新为上节的新来源；本节的旧阶段数量、旧绘图指纹与旧生产session不代表当前结果。

用户已确认全部1000组、所有帧，采用理想双面接收（观察机后方回波也加入并标记前后歧义）。新信号直接写`data/episode_XXXXXX/echoes_with_observer/`，原`echoes/`、图像和标签不改。新IQ=原含噪群IQ+观察机干净项，原噪声样本保留、不按混合功率重归一，原32MHz/PRI等参数保持。逐脉冲运动几何，近场自动用球面逐阵元路径；群标签和观察机参考分开，混叠/原群验收口径分别标记。

生产入口为`generate_observer_echoes.sh`和`echo_processing/run_processing_with_observer.sh`；后者只写`results_with_observer`且禁止覆盖原results。前10组548帧真实生成、FFT、两PNG/谱数组与来源验收先通过，生成49.68s、16worker处理37.56s；这只是小批耗时。远场原核、近场独立公式、双面镜像、恢复/篡改拒绝和实际样本逐元素相加检查均通过。

完整1000组、51,897帧混合IQ与FFT均已完成，全量验收passed，生产session60498已exit0。每帧两张PNG（RD/AE谱图、3D目标图），共103,794张，另有51,897份谱数组；FFT共141,838个候选，不能解释为已分辨同等数量的群成员。原53,897个回波相关文件的device/inode/size/mtime与原metadata/frames/capture来源哈希保持，原results/summary哈希保持。状态与最终审计见`reports/observer_pipeline_status.json`；完整验收见`echo_processing/reports/results_with_observer_validation.json`，代码/来源/全部IQ和图谱文件哈希及内容检查通过。没有待生成或待验收的组，不重复启动或改动冻结生成/处理源码导致指纹不兼容。

实际全部51,897帧均加入观察机，其中后方349帧、距离折叠132帧、多普勒折叠9,895帧、近场2帧。三个实际边界案例e290f0、e596f0和e25f0已独立核对坐标、符号、physical/apparent参考及图谱，真实位置与折叠/镜像参考不混用；真值仅作绘图和事后评价，不进入FFT检测。基站显示与旧outside zoom脚注问题已按用户后续要求通过独立绘图层修正，见下方完成记录；当时三份基础处理源码及基础处理指纹仍冻结；随后按上节授权修复并重算。

生产流程北京时间2026-11-15 22:49:38至2026-11-16 02:37:12，墙钟约3小时47分34秒；生成12worker阶段6790.12s（复用首10组IQ）、FFT64worker阶段5937.36s、全量验收32worker阶段867.57s，另含最终保护审计。日志分别为`reports/observer_echo_generation.log`、`echo_processing/reports/observer_processing.log`和`observer_validation.log`。瓶颈为数据盘IO；一次90秒16路对照8.33帧/s，相邻64路窗口6.16帧/s，短样本改善35.2%不外推全程；所有48个临时暂停worker已恢复、无T态残留，看门狗退出，未持续暂停共享队列进程。新批次可从启动时使用较低并发，避免运行中暂停持锁worker。

观察机漏检诊断也已完成（2026-11-16）：原表观位置5m联合匹配33,742/51,897，未匹配18,155；物理位置另一次联合匹配33,315，未匹配18,582。896组至少1帧表观漏检，各组均有匹配帧；导航666/20,837、跟踪17,489/31,060。只读分析入口为`echo_processing/scripts/analyze_observer_detection.py`，独立快照/角阶段模块为`observer_peak_diagnostics.py`和`observer_angular_diagnostics.py`，原processing三源码/原结果不改。报告复用`echo_processing/reports/observer_detection_analysis.json`及逐帧、逐组CSV。

全部18,155帧阶段诊断覆盖且无错误：原选RD角谱无细化后5m兼容局部峰12,514；选RD距离全部在5m门外5,237；实际角细化将门内格点移到门外392；角相对门槛过滤有关12。12dB只读对照恢复9、16dB共恢复11，恢复均经fullFFT复核；剩1是e3f9角峰低16.7247dB。e3f0角峰低9.2164dB被8dB筛掉，12dB后误差2.4074m，不能外推为全批主要原因。78个快路径候选数值不一致帧严格回退fullFFT与旧候选一致，无削弱parity。跟踪期近距、近Doppler及近角度几何显著共现；阶段分类不能唯一分解相干干涉/混峰等物理原因，理想双面前后ambiguity flag对所有帧true，不能当behind统计。当前统计和逐帧诊断已结束，不重复启动全量FFT或改参数覆盖原图。

基站绘图最新要求（2026-11-16）已全部完成：1000组、51,897张`results_with_observer/episode_*/plots/*_fft_targets_3d.png`统一显示BS=(0,0,10)，X/Y为相对BS的北/东，H=BS_NED_Z-point_NED_Z+10；真正绘图原点为world_BS_NED+[0,0,10]，不按array heading旋转，不修改world记录。高度0仅是BS下方10m参考平面，H<10低于BS，H<0低于该面，不冒称统一地图地面。各轴按真实数据收紧，global自适应Z视觉倍率1/2/3明确标注、local物理比例1，真实负候选保留，XY相邻端点tick重叠已处理。全局BS＋群局部双视图和绿色基站标记保留，原outside zoom文案移除。

最终v4重绘session15347已exit0，32worker墙钟371.58s，51,897张全部新画、0复用，155,691个IQ/NPZ/谱图身份前后相同；报告`echo_processing/reports/station_plots_rendering.json` complete，独立绘图fp为`58e1772de5034308d00eab32fe426afc19dc5ac43eb60684bb70cfd55bc3330f`。原3个处理源码和base processing指纹仍冻结，仅更新3D PNG及绘图哈希/来源和必要清单。root独立核验全部51,897帧core与最初基线一致、原results/数值CSV哈希不变、frameJSON=estimates、所有点正确平移且在bounds内、每帧BS=(0,0,10)、aspect倍率如实；global倍率1/2/3分别2244/24730/24923帧。原验证器抽4组215帧/430PNG通过。

坐标纠正时有意停止过旧BS=(0,0,0)的v3批次：自有parent/32workers全退出，锁内协调1000组、44,459个旧样式提交帧，824行manifest恢复、1 pending完成，core/originalA均未改；最终v4覆盖全部。14个无pending依赖的旧未发布临时PNG缓冲已在核对当前正式图SHA后清理，现无pending/tmp。此前诊断报告保留分析时来源哈希；最新receipt每组original_estimates_sha256可由当前row去plot_rendering并恢复original_3d_artifact_sha256重构，与原诊断sources全部一致，另存本次old/new清单SHA，不改统计。观察机表观未匹配仍18,155/51,897（34.9828%），物理位置未匹配18,582。

以后`run_processing_with_observer.sh`在基础处理成功后自动补画此布局，`--help`不触发重绘；`STATION_PLOT_WORKERS`默认16。只改图或续画使用`render_station_plots.py --workers 32`，可按相同来源/指纹/图SHA复用，不重新读IQ内容或算FFT。全部批量更新与核验均已结束，不重复启动。

成功组与门限边界后续查询已完成：104组/5507帧观察机全程表观5m匹配，其中90组物理位置也全帧匹配，过滤名单`echo_processing/reports/observer_detection_perfect_episodes.csv`。成功组track最近群距离差median12.754m，对照其它组2.661m；全部5507成功组帧native RD overlap=false，说明R/Doppler至少一维分离的重要性（非充分保证）。示例e2 47/47、最大误差0.515m、全程ΔR≥14.710m但17帧速度混叠；e350 49/49、max0.834m、无behind/range/Doppler alias，R/Doppler互补。不能把UAV11/19视觉资产当作RF更易识别的原因，也不表示group全员已独立分辨。

用户追加问“有观察机峰但误差超5m而未匹配吗”：e10f20 candidate P3已用actualIQ单帧独立复核，3D误差5.094636m，range误差0.387627m、Doppler误差0.373315Hz、总方向偏0.751544°，横向5.082301m；距任一群成员≥24.7625m。mixed−source_group隔离clean observer后原FFT只有一峰，误差0.250168m；混合P3 nativeRD格observer功率比group+noise高10.10dB，支持observer相关候选而非无回波。P3在group detail bounds外，只出现在global/JSON；不要误以为局部只有2点即算法未输出P3。全量最近候选误差(5,6]m有476帧，仅属几何统计，不保证每个都已确认observer身份。未改原信号/阈值/结果，不重新跑全量。

e2f36远处P2问题已只读查明：P3为observer正确候选，误差0.311397m；P2/P4为近端射空间FFT边界伪峰（不是新飞机/绘图错/普通Z旁瓣/严格内部栅瓣/前后镜像）。P2与P1共享RD[24,300]，R351.279447m、fd−158.316768Hz；P4与P3共享RD[24,285]，R333.419710m、fd−156.130379Hz。P1/P3 az−77.994°/−76.187°，P2/P4 az+89.942°，后者uy²+uz²=.999999顶在可见域边界。真假uy差1.969209/1.961254接近周期2、uz几乎相同，周期主瓣尾跨界后被mask/取峰误收，伪峰仅低0.6265/0.8819dB，能过8dB门槛。原group-only和clean observer-only均各复现一真一假；空间残差真峰0.000703/0.000159、伪峰0.183998/0.277291，当时未用于筛除；当前已用于同RD周期邻域代表选择。P2/P3相距676.464m，因错误方向将同距离回波投到基站另一侧。该历史阶段只解释/核验；当前已完成IQ-only周期边界去重、全帧新旧回归和全量验收，未按真值删点。

更新日期：2026-11-15。用户已更新授权：删除旧生成数据，从1重新生成1000组完整数据，规划、采集、回波三个阶段均使用GPU0–5，统计逐组各阶段及失败重试耗时。

## 回波文件布局

用户要求将回波与RGB放在同一组目录。正式回波现位于`data/episode_XXXXXX/echoes/`，下含`iq/`、`metadata.json`和`frames.jsonl`；根`echoes/episode_XXXXXX`不再作为默认输出位置，也不创建旧路径兼容链接。1000组、51,897帧原字节移动，metadata/帧记录/IQ及原指纹不重写；迁移证明见`reports/echo_layout_migration.json`。

新生成入口经`echo_layout.py`适配到原fast/RF实现，默认`--output-dir data --output-layout nested`。构建器与新worker暂存统一`容器/episode_XXXXXX/echoes`，验证后发布到对应正式data组；历史worker flat暂存可读取并先按原字节接入nested再续跑。出现正式/暂存多份同组IQ时仍拒绝歧义。失败完整重建归档data父目录时已包含nested回波，不会再将子echoes重复归档。历史receipt、源路径与指纹保持原值；监控优先读取正式nested元信息，旧flat路径仅作只读兼容。本轮只调整布局和离线校验，未启动全批生成或采集。

## 当前微调比较任务（训练、独立测试、审计与展示全部完成）

用户明确选择DEIMv2-L微调为无人机单类，并要求YOLO也微调后比较；本次两模型25轮训练、val选权重和阈值、完整held-out test、独立审计及固定RGB展示均已完成。当前本轮仿真场景与已见型号的新航迹推荐DEIMv2-L，YOLO保留为高帧率/低算力方案；不外推真实视频或未知场景。默认仍为原YOLO预训练配置，本次未切换默认模型。原1000组图像/labels/IQ、旧报告、默认权重/profile及冻结训练工件均保持，不能重训、清空或重复启动比较。

- 共享数据：uav_detection/outputs/drone_finetune_dataset，split_manifest SHA f5d9f881621f8c3ff4485b68f5db8c0800794ea20b633000ff26fae11770ae9f。整episode分层700/150/150，seed20261114，1..6、230强制validation。train21748帧163032GT；val4648/34965；test4664/35047，三集合5formation/20asset全覆盖无交叉。RGB symlink，原数据不改不复制；COCO类别0drone，YOLO同样仅class0，逐框反算及两框架实际加载验证通过。
- 两模型均完成25实际epochs、imgsz960、global batch24（每卡8），无Mosaic/Mixup/CopyBlend；DEIM valbatch6 FP32。YOLO AdamW lr.001、默认梯度累积后effective batch约72、轻度缩放/平移/HSV；DEIM原L学习率骨干1.25e-5/头.0005、EMA、flat12/noaug3/stop25、颜色与翻转，epoch22停颜色。YOLO保持宽高比补边，DEIM拉伸960平方并ImageNet归一化；最终文档已记录这是实际方案比较，预训练起点、实际输入形状和优化策略并非完全相同。
- YOLO tools exec session28081已exit0，25轮完成，成功训练调用耗时6461.7895969823秒，best为第4轮val AP50:95=0.8581，weights/best.pt SHA256=`98e22dce053045a5b4e0e5907e3da7191990d0e7ccb713f5d64df9e63db88579`。uav_detection/outputs/training/yolo11s_uav/final_audit.json已pass；内外run manifest均complete，不能重训。日志末pin-memory线程ConnectionResetError发生在最终验证和Results saved之后，是清理warning；不删日志、不因此重训。首轮bootstrap session75971因MKL_THREADING_LAYER冲突失败且未进入epoch，修正GNU后原路径重试，失败耗时及尝试均保留。日志uav_detection/outputs/training/yolo11s_uav.log。
- DEIM新session3319现已exit0，log.txt完整epoch0..24，共25轮；全局最佳best_stg1.pth为epoch24（第25轮），val AP50:95=0.9435114024748389，SHA256=`bff7ed6047a753f7bcff979eba35d63706e9f9bd68c4fc8973c55f67c0ffbfff`。uav_detection/outputs/training/deimv2_l_uav/final_audit.json已pass，run_manifest.status=complete、completion_exit_code=0、EMA updates=22650。run_manifest已冻结SHA256=`7f18cb446cdfa2fa6405ee48b4f7144b53eedfbba08f2b1f959a8f3448ce02fb`，正式模型加载会绑定其指纹，不再修改。四份checkpoint的model/EMA学习参数均有限，只有官方valid_mask=False位置的anchor +inf属于合法buffer；strict809keys和单类头验证通过。checkpoint0024.pth与last.pth训练状态语义相同、日期/序列化不同，均保留不删。日志uav_detection/outputs/training/deimv2_l_uav.log。
- DEIM迁移历史已完整保留：旧session91178在epoch7完整验证后有意SIGTERM（exit1，不是训练失败），在UUID2/4/5共完成8轮；best_before_gpu_migration.pth保存epoch7/AP0.9372901312008268，迁移last SHA256=`9b2ef0c8e7ee8c45391217c0b1e3f5b0526ec0022c5ee771e6b6357cc1691c17`。session3319以官方-r last.pth --use-amp --seed20261114在GPU0/1/3继续epoch8..24，optimizer/EMA/scaler和全局LR续接，恢复val与原epoch7 AP完全一致。源码/config/split/batch24/3 ranks/25完成轮数未变；checkpoint未保存Python/NumPy/Torch/CUDA/worker RNG，随机流差异已记录，不能称逐位等价。active_gpu_assignment.json的9条是YOLO历史3条、旧DEIM3条、新DEIM3条，不能解释为当前9路并发。
- DEIM总墙钟观测14727.196463346481秒，口径为最初launcher时间到最后stdout日志mtime，并非精确进程退出时刻。两段分别6971.718526601791/7742.435307741165秒，合计14714.153834342957秒；迁移gap13.04262900352478秒。官方Training time 2:07:32=7652秒仅为恢复段fit循环，不能替代完整耗时。原COCO safetensors SHA c0d0f45fa62b785126db5b40f5530866fecaab2d340cea812d2ba5f0f5646163、转换初始化SHA046e444727c5a2cfb868d7c28f99ba2f3ed288d314c45b112e941d6a6f7f24d1均保护并已最终复核。
- 类约束与比较实现均已完成：trained.py显式class_ids只能是UAV alias非空子集，输出二次验证ID+label；FineTunedDEIMv2UAVDetector核对run manifest/config/dataset/head后strict加载EMA，仅输出drone。首轮真实CUDA冒烟outputs/training/first_checkpoint_validation_smoke.json仅使用val230/frame42，两模型drone-only、阈值缓存与直接推理一致；这是执行检查，不是最终排名。DEIM专用venv已补齐兼容YOLO包，Torch及共享环境未改。
- 训练源码train.py/trained.py、官方repo/config、weights和run manifests保持冻结；比较eval源码同样冻结SHA256=`0ed16545de4cec3879ccf4e7344dc608b1b67c8fd2c35ad3905abb8ed29ba4ef`。evaluate_trained.py --compare-finetuned使用validation .01 raw预测扫描16档阈值，precision>=.95下最大recall，未达标明确bestF1 fallback；冻结selection后仅一次held-out test。YOLO采用>float32阈值、DEIM采用>=Python阈值，113项CPU边界验证已过。两模型使用已经冻结的best，不能用test挑epoch、调阈值或改源。
- 正式比较session3235已完整完成，summary/status均complete；冻结阈值YOLO=.1、DEIM=.6均仅由val选择。held-out test为150组、4664帧、35047GT：YOLO TP35021/FP937/FN26，P97.3942%、R99.9258%，全员帧4641（99.5069%）、无漏无误帧3904（83.7050%）；DEIM TP35044/FP8/FN3，P99.9772%、R99.9914%，全员帧4661（99.9357%）、无漏无误帧4654（99.7856%）。推荐DEIM用于本轮更重视可靠检出与抑制误检的跟踪前端，不能据此称YOLO架构普遍更差。
- 两模型在同一NVIDIA A100 80GB PCIe、physical GPU1、UUID=`3984280c-dc6b-ec14-78a5-3330e34165db`上同步detect：test平均YOLO7.289990ms、DEIM56.339071ms，中位数7.104242/56.028496ms，P95为8.272206/57.930309ms。包含预处理、前向、后处理及host return，排除暖机、读盘、评分、序列化；不是纯网络forward耗时。正式val+test墙钟1247.899083秒。最终[summary.json](../uav_detection/outputs/training_comparison/summary.json)、[逐组CSV](../uav_detection/outputs/training_comparison/test_episode_metrics.csv)与逐帧缓存均已完成，不重复执行root store中的final_comparison_command或清空输出。
- [independent_audit.json](../uav_detection/outputs/training_comparison/independent_audit.json)状态passed，共2496894项检查，SHA256=`5bf8d9da703a879e59ac5fd0b46a267c7f5b8cbb7ed8f492905e6a7a650118fa`。独立标量IoU及DFS二分图最大匹配复核val16档阈值、完整test、逐组聚合、时延与来源SHA；summary已追加independent_audit和historical_reference。旧预训练YOLO在同150组的R61.5830%/P95.2093%仅为历史参考，使用旧conf.25/imgsz1280，没有新增推理；新模型使用960及val所选阈值，不能称完全同设置或把改善全部归于微调。旧1000组YOLO与raw COCO报告和各自source SHA不变。
- 固定验证集episode230/frame42缓存RGB展示已完成：[对比图](../uav_detection/outputs/training_comparison/validation_episode_000230_rgb/comparison_frame_00042.png)、[YOLO原尺寸图](../uav_detection/outputs/training_comparison/validation_episode_000230_rgb/yolo_frame_00042.png)、[DEIM原尺寸图](../uav_detection/outputs/training_comparison/validation_episode_000230_rgb/deimv2_frame_00042.png)。两个单模型图均1280×720，只输出drone，冻结阈值下均7TP/0FP/0FN；复合图1920×1247，上排缩放全景、下排相同display-only ROI三倍放大。无新推理、未读取test示例、真值仅用于离线评分和固定裁剪，三图经view_image检查；来源和像素SHA见该子目录visualization_manifest.json。
- 训练监控cell1007/986/985已结束，YOLO28081与DEIM3319均exit0，DEIM91178有意迁移结束。正式比较、独立audit与RGB展示已完成，README/implementation_manifest/本HANDOFF均同步为完成。没有待生成数据、待训练轮次或未完成评估；保留已冻结工件、迁移/RNG记录与全部旧证据，不再自动启动训练或比较。

## 当前执行状态

- 本次用户授权已执行完成：旧生成物及旧批次/归档共1932个顶层项清理，20份主/worker站表清零；从episode_000001重新编号到episode_001000。源码、场景资产、地图依赖保留。旧618完整组及001006已不存在，不引用旧状态为当前结果。
- reports/build_000001_1000最终status=complete，规划、采集、回波各1000 passed，0 failed、0 pending；首轮992完整，8组214/226/240/304/505/605/688/946按原seed、完整scenario_spec、原计算和采集GPU UUID完整重生成后全部通过。原构建器704825、重建器1189160、监视器705382均已退出；六路自有场景进程退出、RPC42120–42125无listener，未干预其他用户任务。
- 三阶段均有真实GPU0–5计算：CUDA规划谱筛、Unreal Vulkan采集、CUDA回波合成/FFT；UDF、地面、几何及原独立验收的CPU部分保留。规划/回波按原UUID亲和续跑，采集六路独立端口/场景。单站、V7和其它固定编队人数、最近邻5m、128点32MHz、前5帧2≤K<M以及全部飞行/相机/RF物理约束未放宽。
- 逐组全阶段累计耗时147025.875024秒，平均147.025875秒/组，包含所有失败、重试与重生成；不是并行批次墙钟。平均阶段：规划含选址56.428731秒、采集51.645482秒、图像/标签验收8.742417秒、回波25.968002秒、IQ复核4.235437秒；重建归档总5.807163秒，即按1000组平均0.005807秒。各类验收合计12.977854秒/组。
- 规划内部平均：几何24.967490秒、选址/谱筛6.776969秒、引导3.514923秒、IO/断点15.483953秒、其它0.007813秒，内部合计50.751148秒；初始化/绘图/封装5.677582秒。1274次规划调用，原1256次+重建18次；失败规划累计24992.532458秒，所有失败阶段累计25073.129245秒。6315个计时attempt无缺失/下界，最终独立审计已核对全部ledger与CSV/JSON。
- 批次从2026-11-13 19:43:08.590到2026-11-14 03:09:52.161（北京时间），实际26803.571223秒，约7小时26分44秒。首轮三阶段墙钟10496.713050/9155.927694/6029.494899秒；修复轮677.243507/152.082429/115.166960秒。六阶段累计26626.628539秒，其余阶段间隔及修复准备176.942685秒。首轮和修复轮都完整保留在phase_run_history，不能只用最终phase_runs算总墙钟。
- episode_timing.csv/json保留1000行和各组所有generation；每组timing.json为原始attempt账本。兼容字段mean_wall_seconds_per_timed_episode仍是旧规划均值口径，完整均值应使用total_all_attempts_seconds/1000；rebuild_prepare的stage_mean仅对8个实际重建组，不要直接加到1000组均值。validate同时含采集阶段与回波阶段的图像/标签复核；老attempt可按worker_id gpu*/echo*区分，新generation另有phase字段。
- 首轮8个失败为实际位置回读的小精度变化使相干谱跌破原门槛，不是CUDA数值误差。214原含噪frame3谷深1.010640→0.989848dB，CPU同样失败。226含噪frame2；240/304/505/605/688/946为无噪frame4/0/1/3/3/3。未改变种子、噪声或1dB阈值，未补写虚假标签。
- 修复已原位落地到group_planner.py、joint_station_search.py、build_dataset.py、build_dataset_parallel.py。其余32源码与configuration_at_start.json原SHA一致，原RF三核心、planning_range_fast、generate_echoes_fast、echo_acceleration、station_ground均未动；scripts仍36个源码，没有新增测试脚本或版本源码副本。搜索版本random_station_first_v11，反馈版本random_station_routes_v7；原startup快照保留，重建新合同诚实绑定新源码/证据。
- --rebuild-failed只允许明确失败白名单，在原完整job范围内先验资格、再将旧plan/完整capture/部分IQ/receipts归档到该组generations/generation_0001/archive。旧报告和checkpoint仅存证；新搜索保持原seed/spec/UUID，正常拒绝旧route+station。当前8组generation均complete；旧失败证据与计时是当前审计/恢复输入，不能当临时垃圾删除。成功992组不重写。
- 新候选附加经验q=(p.astype(float32)*float32(100)*float32(.01)).astype(float64)，完整轨迹先q再计算世界速度/全程RF物理，前5谱和原seed含噪门槛不变。原1000组51934帧实测最大q残差2.384185791e-7m；8旧失败中7组全轨迹exact，688只有第47帧两Y分量残差1.19209e-7m，前6帧exact。它是经验近似，不是普遍严格误差保证；最终实际IQ验收保留。
- 修复验证：36源码AST、独立补丁审阅、归档两中断窗口恢复、成功白名单拒绝、原UUID调度、旧计时追加、1000行汇总、已有新plan复用不重复内部计时、phase异常保留旧wall均通过。正式CUDA九例001+8旧失败分别通过/准确拒绝，真实CUDA规划45帧、合成/FFT各12次，完整frame4→5速度核对通过；无测试IQ落盘。
- 应用后992成功组的CPU父source/config/software/CUDA provenance及2976份阶段receipt全部核对通过，78.077秒；status/master配置未被测试写入。最终1000组独立审计全部通过：51,897帧；5000 required帧均满足2≤K<M（K2=4652、K3=345、K4=3），其余46,897帧required=false且无passed。全量NPY头、RGB/depth/IQ存在与计数、来源SHA、验收记录、8组generation证据与计时均通过；实际CUDA合成51,897次、FFT5000次，三阶段六UUID全覆盖，另每卡抽1帧SHA及有限性通过。摘要已写入原reports/planning_site_optimization/regression_summary.json -> latest_full_regeneration.final_audit。当前没有未完成生成任务；不自动再次启动。

- 用户随后要求检测模型在每组跟踪阶段的成功率，已完成六卡全量RGB评估：1000组、31,060个track帧、233,044个目标实例，导航帧排除且末帧纳入。现有YOLO11s权重未训练/修改；conf0.25、imgsz1280、NMS0.5、评估IoU≥0.5有效一对一匹配。总体目标召回61.0301%，逐组平均61.2115%，精确率95.1529%，全员检出帧6.2492%，整段每帧全员检出5组。逐组CSV与全帧预测在`/data7/ysq/GroupTargets/results/uav_detection/outputs/tracking_evaluation/`；summary独立审计通过，数据源不改。仅原位扩展uav_detection/evaluate_trained.py，更新原README及implementation_manifest，未新增源码/测试脚本。

## 此前CPU优化验证（历史，数据已清理）

## 最新实测与验证

记录：reports/planning_site_optimization/regression_summary.json -> latest_planning_optimization；简要日志复用regression.log。

- 对照固定seed20261116，V7/UAV12/直线、5m间距、跟踪185m，单CPU线程；两边都验收前5帧，均在第17855次尝试成功，57帧。基线33.368816秒，新实现15.059972秒，约2.22倍/减少54.9%。包括import、地图初始化和全部失败尝试，不含正式落盘、绘图、仿真采集、回波生成；这是单例，不是平均值或完整数据生成耗时。
- 旧内部：几何9.688049秒、选址/谱筛18.730483秒、引导2.018245秒。新内部12.169540秒：几何8.562229、选址/谱筛1.470833、引导1.867252、IO/断点0.257176、其它0.012050；初始化2.890432秒。分项不重复计时。
- 主要收益为UDF前置：候选关键帧谱检查2257→21，完整窗口781→7；本轮复用23个帧谱，实际快速预测244帧（包含相对布局扫描），回退0帧。单个相同候选关键帧+窗口预测8→5，审计rows逐项完全相同。
- 正式CLI临时目录验证：1000次预算耗尽4.113588秒，再从attempt1000续算到17855成功16.358438秒，合计20.472026秒（含两次初始化、报告/计划落盘及最终预览）。与直跑的所有帧、站点、规格及质量结果精确相同。旧输入报告未改。
- 模拟accepted报告已写但计划未落盘：从17792断点重算同一候选，5.021668秒，帧及站点一致；改变窗口为4帧的续跑明确拒绝。测试产物均自动清理。
- 控制器JSON恢复后203次提案及完整动态状态逐步相同；连续260次与129后恢复至260的checkpoint逐字段相同。构建器12项恢复边界检查通过，覆盖新子进程/报告未生成、反馈尚未提交、接受后未写plan、预算同时耗尽、旧游标及篡改拒绝。
- 前5窗口正式IQ函数检查：0..4帧required=true且passed，第5帧required=false且无passed；后帧RF物理越界和不足5帧输入仍拒绝。旧000001/000002保留512点、全帧原配置；001006保留冻结10帧规则及IQ指纹。
- 36份源码语法通过；68份保护文件哈希均未变，包括原RF/峰包装、001006计划/源标签/metadata/57份IQ以及原批次状态。只在现有文件上修改，无独立测试脚本或新增报告目录。

## UDF对照说明

用户补问是否像/data7/ysq/Worldmodel使用UDF，已查其code/src/planer/trajectory_generator_recovery_with_3_jammers.py：两边均使用预计算UDF查距离。Worldmodel还在采样起点和逐步扩展路径时检查；本项目先构造保持冻结运动类型/步长/编队的整段候选，再批量检查。本次已将采样位置检查提前，未引入逐步绕障改变直线等冻结运动类型。UDF是unsigned，屋顶/内部排除仍须保留。仅只读Worldmodel，未改共享工程。


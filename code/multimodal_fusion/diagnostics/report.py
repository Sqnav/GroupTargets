"""Small summary figures and a Chinese D2 report; no full-frame plot sweep."""
import csv
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from ..scripts.common import atomic_json


def number(value):return 'N/A' if value is None else f'{value:.4f}'
def percent(value):return 'N/A' if value is None else f'{value:.2%}'


def summary_plots(destination,metrics,results):
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/f'group_targets_d2_plots_{os.getuid()}'))
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    data=metrics['by_window_and_split'];labels=[];interval=[];discrete=[];unique=[];conflict=[];observer=[]
    for window,groups in data.items():
        for split in ('train','validation','dev'):
            if split not in groups:continue
            r=groups[split];labels.append(window+' / '+split)
            interval.append(r['coverage'].get('interval',{}).get('among_matched_valid',np.nan))
            discrete.append(r['coverage'].get('1.0',{}).get('among_all_gt',np.nan))
            count=r['counts'];den=count.get('members_with_valid_candidates',0)
            unique.append(sum(i*count.get(f'unique_effective_{i}',0) for i in range(1,6))/den if den else np.nan)
            conflict.append(r['member_pair_overlap_rate']);observer.append(r['observer_geometric_overlap_rate'])
    interval,discrete,unique,conflict,observer=([np.nan if value is None else value for value in items]
        for items in (interval,discrete,unique,conflict,observer))
    def canvas(title):
        f=Figure(figsize=(13,5.5),dpi=120,layout='constrained');FigureCanvasAgg(f);f.suptitle(title,fontsize=16);return f
    x=np.arange(len(labels));f=canvas('D2 candidate coverage (GT is diagnostic only)');ax=f.subplots()
    ax.bar(x-.18,interval,.35,label='Depth interval / valid matched GT')
    ax.bar(x+.18,discrete,.35,label='Nearest candidate <= 1 m / all GT')
    ax.set_xticks(x,labels,rotation=15);ax.set_ylim(0,1.05);ax.set_ylabel('Coverage fraction');ax.legend();f.savefig(destination/'coverage.png');f.clear()
    f=canvas('D2 coarse-grid ambiguity and observer support overlap');axes=f.subplots(1,2)
    axes[0].bar(x,unique);axes[0].set_xticks(x,labels,rotation=20);axes[0].set_ylabel('Mean distinct valid windows / member')
    axes[0].set_ylim(0,5.2)
    axes[1].bar(x-.18,conflict,.35,label='Member pairs with intersecting support')
    axes[1].bar(x+.18,observer,.35,label='Candidates intersecting observer CPI support')
    axes[1].set_xticks(x,labels,rotation=20);axes[1].set_ylabel('Fraction (geometric overlap)');axes[1].legend(fontsize=8)
    f.savefig(destination/'evidence_overlap.png');f.clear()
    f=canvas('D2 fixed-score ranking: expected credit across tied candidates');ax=f.subplots()
    records=[]
    for window,groups in data.items():
        chosen='validation' if 'validation' in groups else 'dev' if 'dev' in groups else 'all'
        for feature,r in groups[chosen]['ranking'].items():
            records.append((window+' / '+feature,r['oracle_top1_credit']['mean'],r['uniform_oracle_credit']['mean']))
    if records:
        indices=np.arange(len(records));ax.barh(indices-.18,[r[1] for r in records],.35,label='Highest feature score')
        ax.barh(indices+.18,[r[2] for r in records],.35,label='Uniform among score-eligible candidates')
        ax.set_yticks(indices,[r[0] for r in records],fontsize=9);ax.legend(fontsize=9);ax.set_xlim(0,1.05)
    ax.set_xlabel('Oracle-nearest candidate credit');f.savefig(destination/'candidate_ranking.png');f.clear()
    # At most one middle-frame matrix page per five evenly spread episodes per window.
    from ..plotting.render import evenly_spaced
    by_window={}
    for row in results:by_window.setdefault(row['window'],[]).append(row)
    sample_root=destination/'samples';sample_root.mkdir(exist_ok=True)
    for window,rows in by_window.items():
        for row in evenly_spaced(sorted(rows,key=lambda r:r['directory']),5):
            folder=Path(row['directory']);frames=list(map(json.loads,(folder/'frames.jsonl').read_text().splitlines()))
            frame=frames[len(frames)//2];fid=frame['frame_idx']
            with np.load(folder/f'frame_{fid:05d}.npz',allow_pickle=False) as arrays:
                iou=arrays['member_union_iou'];influence=arrays['observer_core_fraction'];ids=arrays['track_ids']
            f=canvas(f"D2 shared support | {frame['episode_id']} frame {fid:05d} | {window}");axes=f.subplots(1,2)
            if len(ids):
                a=axes[0].imshow(iou,vmin=0,vmax=1,cmap='viridis');f.colorbar(a,ax=axes[0],label='Valid-bin union IoU')
                axes[0].set_xticks(range(len(ids)),[f'UAV{i:03d}' for i in ids],rotation=45)
                axes[0].set_yticks(range(len(ids)),[f'UAV{i:03d}' for i in ids]);axes[0].set_title('Cross-member evidence overlap')
                a=axes[1].imshow(influence,vmin=0,vmax=1,cmap='magma',aspect='auto');f.colorbar(a,ax=axes[1],label='Candidate bins in observer support')
                axes[1].set_yticks(range(len(ids)),[f'UAV{i:03d}' for i in ids]);axes[1].set_xlabel('Candidate index');axes[1].set_title('Navigation-predicted observer support')
            else:
                for ax in axes:ax.text(.5,.5,'No visual members',ha='center');ax.set_axis_off()
            f.savefig(sample_root/f"{window}_{frame['episode_id']}_frame_{fid:05d}.png");f.clear()


def write_report(destination,metrics,scope,config,results,plots=True):
    destination=Path(destination);atomic_json(destination/'metrics.json',metrics)
    with (destination/'feature_statistics.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['window','split','feature','near_count','near_mean','near_std','far_count','far_mean','far_std','ordered_pair_count','predeclared_direction','score_transform','predeclared_direction_credit','tie_fraction','spearman_member_count','mean_signed_spearman_raw_feature_vs_abs_error','mean_absolute_within_member_spearman'])
        for window,groups in metrics['by_window_and_split'].items():
            for split,r in groups.items():
                for name,entry in r['feature_statistics'].items():
                    a=entry['groups']['within_depth_tolerance'];b=entry['groups']['outside_depth_tolerance']
                    rho=entry['spearman']
                    writer.writerow([window,split,name,a['count'],a['mean'],a['std'],b['count'],b['mean'],b['std'],entry['pair_count'],entry['predeclared_direction'],entry['score_transform'],entry['predeclared_direction_credit'],entry['tied_feature_pair_fraction'],rho['member_count'],rho['mean_signed_rho'],rho['mean_absolute_rho']])
    lines=['# D2：成员条件化雷达查询诊断','',
        f"范围：{len(scope['episodes'])} 段，{metrics['unique_physical_frames']} 个独立物理帧，{scope['frame_window_tasks']} 个帧/窗任务。两种窗分别统计，同一回波不作为两次独立观测。",'',
        '## 诊断边界','',
        '本阶段不训练网络，不改变 D1 候选、视觉深度、位置、速度或身份关联，不执行 Phase E/F。GT 只用于事后匹配和评价。',
        '成员框复用视觉模块的 IoU Hungarian 匹配，不把 Track ID 当作 GT ID，不用三维近邻选择有利标签。',
        f"匹配 IoU 阈值 {config['match_iou']}；深度真值为 (p_GT-o)·d。未匹配 GT 在全 GT 覆盖率中计为失败，误检另行统计。",'',
        f"上游 sigma 状态：{', '.join(metrics['uncertainty_status'])}；Doppler 物理轴标记：{metrics['physical_velocity_axis_verified']}。sigma 范围是提案范围，不自动解释为校准置信区间。",'',
        'TRAIN 包含冻结视觉模型见过的训练数据；验证集独立列出。保持现行 TRAIN/Validation episode 划分，不新增数据集划分。','',
        '## D2.1 候选覆盖率','',
        '| 窗 | 划分 | GT数 | 匹配数 | 区间覆盖/有效匹配 | 区间覆盖/全GT | 离散候选≤1m/全GT | 最近候选深度MAE(m) | P95(m) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for window,groups in metrics['by_window_and_split'].items():
        for split,r in groups.items():
            c=r['coverage'].get('interval',{});d=r['coverage'].get('1.0',{});s=r['statistics'].get('nearest_abs_depth_error_m',{})
            lines.append(f"|{window}|{split}|{r['counts'].get('gt',0)}|{r['counts'].get('matched',0)}|{percent(c.get('among_matched_valid'))}|{percent(c.get('among_all_gt'))}|{percent(d.get('among_all_gt'))}|{number(s.get('mean'))}|{number(s.get('p95'))}|")
    lines+=['','区间覆盖与离散覆盖是不同指标；另存 0.5/1/3/5m 离散覆盖、最近候选三维误差和射线横向误差。后者是单纯沿射线改深度无法消除的误差。','',
        '## D2.2 查询分辨率与 D2.3 成员间冲突','',
        '| 窗 | 划分 | 有效成员 | 平均有效唯一窗口/5 | 候选内平均IoU | 成员对支持重叠率 |',
        '|---|---|---:|---:|---:|---:|']
    for window,groups in metrics['by_window_and_split'].items():
        for split,r in groups.items():
            c=r['counts'];n=c.get('members_with_valid_candidates',0);unique=sum(i*c.get(f'unique_effective_{i}',0) for i in range(1,6))/n if n else None
            lines.append(f"|{window}|{split}|{n}|{number(unique)}|{number(r['statistics'].get('mean_within_candidate_iou',{}).get('mean'))}|{percent(r['member_pair_overlap_rate'])}|")
    lines+=['','重叠严格使用物理有效的四维 bin 集合交并比，包含周期 FFT 边界和 RD/AE 掩码。空/无效窗口不作为零重叠的有效证据。',
        '逐帧 NPZ 保存候选 [N,K,N,K] IoU/相交单元数、成员候选并集 [N,N] IoU 和有效窗口分组。几何相交说明访问同一共享观测区域，不证明同一物理散射源。',
        '两种窗采用相同的查询网格与窗口大小，所以几何重叠指标相同是预期结果；实际功率和旁瓣分布可以不同。','',
        '## D2.4 观察机条件化四维证据查询','',
        '观察机保持独立非群成员身份。其查询使用报告的相机光心导航位置、姿态与过去帧的物理时间差分速度；不读取群成员 GT，也不使用 observer_reference 决定查询。',
        '速度有效时按 t[p]=p·PRI 预测 40 个脉冲位置，构造局部四维窗的并集，并实际读取 HDF5 混合功率；复用既有 RadarVolume，不重做 FFT、不训练观察机检测器。',
        '第一帧缺少历史速度时，保留位置查询与全 Doppler 搜索，明确 cpi_valid=false；不把零速度当作已知运动，不宣称已经覆盖未知的 CPI 轨迹。',
        'RF 点已是光心，姿态不再重复施加安装偏移；未引入姿态相关 RCS 模型。observer_reference 仅用于单列的事后参考窗和导航误差诊断。','',
        '| 窗 | 划分 | 有效CPI预测帧 | 仅位置帧 | 候选与观察机支持区域相交比例 | 参考CPI区域平均召回 | 导航位置误差均值(m) | 导航速度误差均值(m/s) |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for window,groups in metrics['by_window_and_split'].items():
        for split,r in groups.items():
            c=r['counts'];recall=r['statistics'].get('observer_CPI_region_recall',{}).get('mean')
            position=r['statistics'].get('observer_navigation_position_error_m',{}).get('mean')
            velocity=r['statistics'].get('observer_navigation_velocity_error_m_s',{}).get('mean')
            lines.append(f"|{window}|{split}|{c.get('observer_cpi_valid_frames',0)}|{c.get('observer_position_only_frames',0)}|{percent(r['observer_geometric_overlap_rate'])}|{percent(recall)}|{number(position)}|{number(velocity)}|")
    lines+=['','这里的影响比例是潜在空间支持重叠，不是观察机能量占比。混合 IQ 的功率包含相干交叉项，窗口外旁瓣也可能影响成员；仅由这些混合功率不能识别独立观察机贡献。',
        '参考 CPI 区域召回仅比较离线 observer_reference 几何窗，并非实际独立回波支持的检测召回。观察机产物另存近场风险与 support_certified=false；原生窗不是经过校准的物理支持保证。',
        '导航输入是仿真记录的相机位姿，不代表已建模真实机载导航噪声。速度误差反映过去帧因果差分与仿真参考速度之间的差异；完整分位数另存 metrics.json。','',
        '## D2.5 证据区分能力','',
        '默认以功率、均值、能量和峰值对比度的较大值做离线排序。Doppler 未验收时屏蔽插值功率与插值权重，不将速度假设暗中带入候选排序。最高分并列时平均计算正确率和误差。',
        '24 维特征采用预先写入配置的方向和变换：偏移取绝对值后较小更好，离散程度较小更好，方向 0 表示不作单调性假设；不从验证集选择符号。固定方向的成对信用中，分数相同记 0.5。',
        '另算每个成员内部至少三个有效候选的原始特征—绝对深度误差 Spearman ρ，汇总有符号均值和 |ρ| 均值。正 ρ 表示原始特征随误差增大；|ρ| 只描述单调关系强度。五候选的 |ρ| 可能因偶然性偏大，不能单独作为显著性证据。','',
        '| 窗 | 划分 | 固定分数 | 有效成员 | 最近GT候选Top1信用 | 同集合随机信用 | 期望绝对深度误差(m) | 平均遗憾(m) |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for window,groups in metrics['by_window_and_split'].items():
        for split,r in groups.items():
            for name,s in r['ranking'].items():
                lines.append(f"|{window}|{split}|{name}|{s['oracle_top1_credit']['count']}|{percent(s['oracle_top1_credit']['mean'])}|{percent(s['uniform_oracle_credit']['mean'])}|{number(s['expected_abs_depth_error_m']['mean'])}|{number(s['regret_m']['mean'])}|")
    lines+=['','### Episode 级配对 Bootstrap','',
        f"固定随机种子 {config.get('bootstrap_seed',1729)}，重复 {config.get('bootstrap_replicates',1000)} 次，置信度 {percent(config.get('bootstrap_confidence',.95))}。每次整段重采样 episode，段内所有帧和成员保持在一起；统计量采用成员加权的总和/数量比值。", 
        '两种方法使用同一批成员，报告配对差值。Top1−随机大于 0 更好；MAE−视觉小于 0 更好。Top1 差值以百分数格式展示，表示百分点差，非相对提升比例。区间包含 0 只说明证据不足，不能宣称方法等价。矩形窗和 Hann 窗来自相同回波，分别计算区间，不当成独立样本。','',
        '| 窗 | 划分 | 分数 | 有效episode | 配对成员 | Top1−随机 | 区间下限 | 区间上限 | MAE−视觉(m) | 区间下限(m) | 区间上限(m) |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for window,groups in metrics['by_window_and_split'].items():
        for split,r in groups.items():
            for name,s in r.get('episode_paired_bootstrap',{}).items():
                if s is None:continue
                top=s['top1_minus_uniform'];mae=s['mae_minus_visual_m']
                lines.append(f"|{window}|{split}|{name}|{s['episodes']}|{s['paired_members']}|{percent(top['estimate'])}|{percent(top['lower'])}|{percent(top['upper'])}|{number(mae['estimate'])}|{number(mae['lower'])}|{number(mae['upper'])}|")
    lines+=['','### 固定方向与方向无关的特征统计','',
        '此处展示验证集（缺少验证集时展示 TRAIN）；全划分的原始近/远分布、固定方向信用与相关性在 feature_statistics.csv 和 metrics.json。常数或有效候选不足的 Spearman 标为 N/A。','',
        '| 窗 | 特征 | 固定方向 | 分数变换 | 固定方向信用 | Spearman成员数 | 平均ρ | 平均绝对ρ |',
        '|---|---|---:|---|---:|---:|---:|---:|']
    for window,groups in metrics['by_window_and_split'].items():
        chosen='validation' if 'validation' in groups else 'dev' if 'dev' in groups else 'train' if 'train' in groups else 'all'
        for name,s in groups[chosen]['feature_statistics'].items():
            rho=s['spearman']
            lines.append(f"|{window}|{name}|{s['predeclared_direction']}|{s['score_transform']}|{percent(s['predeclared_direction_credit'])}|{rho['member_count']}|{number(rho['mean_signed_rho'])}|{number(rho['mean_absolute_rho'])}|")
    lines+=['','### 与视觉深度和候选理想下界对照','',
        '| 窗 | 划分 | 视觉μ绝对深度MAE(m) | GT最近候选理想MAE(m) | 最大功率排序期望绝对误差(m) |',
        '|---|---|---:|---:|---:|']
    for window,groups in metrics['by_window_and_split'].items():
        for split,r in groups.items():
            baseline=r['statistics'].get('visual_abs_depth_error_m',{}).get('mean')
            oracle=r['statistics'].get('nearest_abs_depth_error_m',{}).get('mean')
            power=r['ranking'].get('local_max_power',{}).get('expected_abs_depth_error_m',{}).get('mean')
            lines.append(f'|{window}|{split}|{number(baseline)}|{number(oracle)}|{number(power)}|')
    lines+=['','这些是离线诊断数字，不会写回任何深度或位置。是否进入 Phase E/F 需要结合覆盖、共享冲突、观察机支持和验证集区分能力综合判断。','',
        '## 文件与复现','',
        '- `metrics.json`：按窗与 TRAIN/验证集分组的五项诊断。',
        '- `feature_statistics.csv`：24 维特征的近/远候选统计与成对区分能力。',
        '- `<window>/<episode>/frames.jsonl`：GT 匹配、投影深度、覆盖、排序、观察机状态与参考评价。',
        '- `<window>/<episode>/frame_*.npz`：有效四维区域的候选/成员/观察机重叠矩阵与事后误差标签。',
        '- `observer_queries/`（相邻结果模块）：仅由导航状态生成的独立观察机查询特征、Doppler 曲线和 CPI 支持区域。',
        '- `complete.json` 与根 `summary.json`：数据、代码、配置和输出 SHA；不改变原始数据的来源记录。',
        '- 图像仅 3 张汇总图和最多 10 张矩阵示例，不生成全量逐帧诊断图。','']
    from .run import implementation_sha
    from ..scripts.common import sha_file,digest
    lines += ['D2 分析实现 SHA256：`'+implementation_sha()+'`。',
        '观察机查询实现 SHA256：`'+sha_file(Path(__file__).resolve().parents[1]/'observer/query.py')+'`。',
        '诊断配置 SHA256：`'+digest(config)+'`。','']
    (destination/'D2_QUERY_DIAGNOSTICS_CN.md').write_text('\n'.join(lines))
    if plots:summary_plots(destination,metrics,results)

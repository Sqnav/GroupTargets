#!/usr/bin/env python3
"""Render one dataset-wide dashboard from the evaluations embedded in FFT PNGs."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from fft_detection import PNG_RECORD, SCHEMA, summarize
from process_echoes import ROOT, WORKSPACE, sha_bytes, sha_file


def read_evaluations(folder, source, workers):
    expected = {}
    keys = ('frame_idx', 'physical_time_s', 'iq_sha256', 'target_ids',
            'target_positions_ned_m', 'observer_reference')
    for episode in sorted(source.glob('episode_*')):
        frames_path = episode / 'echoes/frames.jsonl'
        meta = json.loads((episode / 'echoes/metadata.json').read_text())
        frames = [json.loads(line) for line in frames_path.read_text().splitlines()]
        if (meta.get('status') != 'complete' or len(frames) != meta['frame_count'] or
                [row['frame_idx'] for row in frames] != list(range(len(frames)))):
            raise ValueError(f'Incomplete episode: {episode.name}')
        if meta.get('frames_sha256') and sha_file(frames_path) != meta['frames_sha256']:
            raise ValueError(f'Changed frame manifest: {episode.name}')
        for frame in frames:
            row = {key: frame[key] for key in keys if key in frame}
            key = Path(episode.name) / f"frame_{row['frame_idx']:05d}.png"
            expected[key] = (row['iq_sha256'], sha_bytes(json.dumps(row, sort_keys=True).encode()))
    if not expected:
        raise ValueError('No dataset frames found')
    actual = {path.relative_to(folder) for path in folder.glob('episode_*/*.png')}
    if actual != set(expected):
        raise ValueError(f'Visualization coverage differs: missing={len(set(expected)-actual)}, '
                         f'extra={len(actual-set(expected))}')
    code_sha = {name: sha_file(ROOT / 'scripts' / name)
                for name in ('fft_detection.py', 'process_echoes.py')}

    def read(key):
        with Image.open(folder / key) as image:
            record = json.loads(image.info[PNG_RECORD])
            image.verify()
        binding, row = record['binding'], record['evaluation']
        if (binding.get('schema') != SCHEMA or binding.get('code_sha256') != code_sha or
                (binding['source_iq_sha256'], binding['labels_sha256']) != expected[key]):
            raise ValueError(f'Stale or incompatible frame: {key}')
        if (row['episode_id'] != key.parent.name or row['frame_idx'] != int(key.stem[6:]) or
                row['tp'] + row['fn'] != row['gt_count'] or row['tp'] != len(row['matches']) or
                row['fp'] != len(row['unmatched_detection_ids'])):
            raise ValueError(f'Inconsistent evaluation: {key}')
        return row, binding

    rows, config = [], None
    digest = hashlib.sha256()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row, binding in tqdm(pool.map(read, sorted(actual)), total=len(actual),
                                 desc='FFT overview: read saved evaluations', unit='frame'):
            if config is None:
                config = binding['config']
            elif config != binding['config']:
                raise ValueError('Mixed detector/evaluation configurations')
            digest.update(json.dumps([row['episode_id'], row['frame_idx'], binding],
                                     sort_keys=True).encode())
            rows.append(row)
    return rows, config, dict(frame_bindings_sha256=digest.hexdigest(), code_sha256=code_sha,
                              dataset_protocol_sha256=sha_file(source / 'protocol.json'))


def render_overview(rows, cfg, provenance, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    font = 'sans-serif'
    for candidate in ('/usr/share/fonts/noto/NotoSansCJKsc-Regular.otf',
                      '/usr/share/fonts/wqy/wqy-microhei/wqy-microhei.ttc',
                      '/usr/share/fonts/google-droid-fonts/DroidSansFallback.ttf'):
        try:
            font_manager.fontManager.addfont(candidate)
            font = font_manager.FontProperties(fname=candidate).get_name()
            break
        except (OSError, RuntimeError):
            continue
    plt.rcParams.update({'font.family': font, 'font.size': 14, 'axes.titlesize': 17,
                         'axes.labelsize': 13, 'xtick.labelsize': 12, 'ytick.labelsize': 13,
                         'axes.unicode_minus': False, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.facecolor': '#f5f7fb'})
    colors = dict(gt='#3569a8', fft='#dc8635', tp='#16877f', fp='#c45158', fn='#d5a340')
    metrics = summarize(rows, cfg)
    gt = np.array([row['gt_count'] for row in rows])
    detected = np.array([row['tp'] + row['fp'] for row in rows])
    episodes = defaultdict(list)
    for row in rows:
        episodes[row['episode_id']].append(row)
    count_stats = dict(gt=int(gt.sum()), fft=int(detected.sum()),
                       fft_to_gt_ratio=float(detected.sum() / gt.sum()),
                       gt_mean_per_frame=float(gt.mean()), fft_mean_per_frame=float(detected.mean()),
                       same_count_frame_rate=float(np.mean(gt == detected)))
    figure, axes = plt.subplots(2, 3, figsize=(24, 14), facecolor='#f5f7fb')
    figure.subplots_adjust(left=.065, right=.975, bottom=.135, top=.84, wspace=.38, hspace=.52)
    figure.suptitle('雷达 FFT 检测与定位 · 全量指标总览', fontsize=28, fontweight='bold', y=.975)
    figure.text(.5, .925,
                f"{len(episodes):,} 段航迹  |  {len(rows):,} 帧  |  群成员＋观察机  |  "
                f"矩形窗  |  原生 16×16 空间 FFT  |  三维一对一匹配门槛 ≤ {cfg['evaluation_gate_m']:g} m",
                ha='center', fontsize=15, color='#49576c')
    figure.text(.5, .885,
                f"GT 总数 {count_stats['gt']:,}    FFT 检测点 {count_stats['fft']:,}    "
                f"成功匹配 {metrics['tp']:,}    平均每帧：GT {gt.mean():.2f} / FFT {detected.mean():.2f}",
                ha='center', fontsize=17, color='#1e344e')
    for ax in axes.flat:
        ax.set_facecolor('white')
        ax.set_axisbelow(True)
        ax.grid(axis='x', alpha=.16)

    ax = axes[0, 0]
    ax.set_title('A  GT 与 FFT 的累计数量', loc='left', pad=16)
    for y, rest, color in [(1, metrics['fn'], colors['fn']), (0, metrics['fp'], colors['fp'])]:
        ax.barh(y, metrics['tp'], color=colors['tp'], height=.5)
        ax.barh(y, rest, left=metrics['tp'], color=color, height=.5)
        ax.text(metrics['tp']/2, y, f"TP\n{metrics['tp']:,}", va='center', ha='center', color='white', fontsize=12)
        ax.text(metrics['tp']+rest/2, y, f"{'FN 漏检' if y else 'FP 未匹配'}\n{rest:,}",
                va='center', ha='center', color='#1e293b', fontsize=12)
        ax.text(metrics['tp']+rest+gt.sum()*.025, y, f'{metrics["tp"]+rest:,}', va='center', fontsize=13)
    ax.set(yticks=[0, 1], yticklabels=['FFT 检测点', 'GT 目标'],
           xlim=(0, max(gt.sum(), detected.sum())*1.25), ylim=(-.65, 1.65), xlabel='累计数量（每帧分别计数）')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value/10000:g}万' if value else '0'))
    ax.text(0, -.25, f"FFT / GT 数量比 = {100*count_stats['fft_to_gt_ratio']:.2f}%（不是检测率）",
            transform=ax.transAxes, fontsize=12, color='#49576c')

    def percent_bars(ax, labels, values, palette):
        values = np.array([np.nan if value is None else value*100 for value in values])
        ax.barh(np.arange(len(labels)), np.nan_to_num(values), color=palette, height=.55)
        for y, value in enumerate(values):
            ax.text(min(value+1.5, 98) if np.isfinite(value) else 1.5, y,
                    f'{value:.2f}%' if np.isfinite(value) else 'N/A', va='center', fontsize=13)
        ax.set(yticks=np.arange(len(labels)), yticklabels=labels, xlim=(0, 110), xlabel='比例（%）')
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.invert_yaxis()

    ax = axes[0, 1]
    ax.set_title('B  检测与定位匹配指标', loc='left', pad=16)
    percent_bars(ax, ['总体检测率 Recall', '检测精确率 Precision', 'F1', '群成员检测率', '观察机检测率'],
                 [metrics[key] for key in ('recall', 'precision', 'f1', 'member_recall', 'observer_recall')],
                 [colors['tp'], colors['gt'], '#746ab0', colors['tp'], '#67aaa3'])
    ax.text(0, -.25, 'Recall = TP / GT；Precision = TP / FFT 检测点数',
            transform=ax.transAxes, fontsize=12, color='#49576c')

    ax = axes[0, 2]
    ax.set_title('C  成功匹配目标的定位误差', loc='left', pad=16)
    labels = ['总体三维 RMSE', '群成员三维 RMSE', '观察机三维 RMSE', '总体三维 MAE', '总体三维 P95', '总体距离 RMSE']
    values = [metrics['localization']['rmse_m'], metrics['member_localization']['rmse_m'],
              metrics['observer_localization']['rmse_m'], metrics['localization']['mae_m'],
              metrics['localization']['p95_m'], metrics['localization']['range_rmse_m']]
    ax.barh(range(len(labels)), [value or 0 for value in values],
            color=[colors['fp'], '#b57889', '#ae8dab', '#de8b79', '#e2b09e', colors['gt']], height=.55)
    for y, value in enumerate(values):
        ax.text((value or 0)+.08, y, f'{value:.3f} m' if value is not None else 'N/A', va='center', fontsize=13)
    ax.set(yticks=range(len(labels)), yticklabels=labels, xlim=(0, cfg['evaluation_gate_m']*1.24), xlabel='误差（m）')
    ax.invert_yaxis()
    ax.text(0, -.25, f"仅统计 {metrics['tp']:,} 个匹配目标；漏检不进入 RMSE",
            transform=ax.transAxes, fontsize=12, color='#49576c')

    ax = axes[1, 0]
    ax.set_title('D  每条航迹的平均每帧数量', loc='left', pad=16)
    names = sorted(episodes)
    x = [int(name.split('_')[-1]) for name in names]
    for label, color, fn in [('GT', colors['gt'], lambda row: row['gt_count']),
                             ('FFT 检测点', colors['fft'], lambda row: row['tp']+row['fp']),
                             ('成功匹配 TP', colors['tp'], lambda row: row['tp'])]:
        ax.plot(x, [np.mean([fn(row) for row in episodes[name]]) for name in names],
                color=color, linewidth=.9, alpha=.85, label=label)
    ax.set(xlabel='航迹编号', ylabel='数量／帧', ylim=(0, None))
    ax.legend(loc='upper left', fontsize=11, ncol=3, framealpha=.92)
    ax.text(0, -.25, '每段使用全部帧取均值；不做平滑、不抽样',
            transform=ax.transAxes, fontsize=12, color='#49576c')

    ax = axes[1, 1]
    ax.set_title('E  逐帧 FFT 数量与 GT 数量', loc='left', pad=16)
    xbins = np.arange(int(gt.min())-.5, int(gt.max())+1.5)
    ybins = np.arange(-.5, int(max(gt.max(), detected.max()))+1.5)
    hist, _, _ = np.histogram2d(gt, detected, bins=(xbins, ybins))
    mesh = ax.pcolormesh(xbins, ybins, np.ma.masked_equal(hist.T, 0),
                         norm=LogNorm(vmin=1, vmax=max(2, hist.max())), cmap='Blues', rasterized=True)
    figure.colorbar(mesh, ax=ax, pad=.025, fraction=.05, label='帧数（对数色标）')
    ax.plot([gt.min()-.5, gt.max()+.5], [gt.min()-.5, gt.max()+.5], '--', color=colors['fp'],
            linewidth=1.7, label='FFT 数量 = GT 数量')
    ax.set(xlabel='GT 数量／帧', ylabel='FFT 检测点／帧', xticks=np.arange(gt.min(), gt.max()+1))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(False)
    ax.text(0, -.25, f"数量相等帧：{100*count_stats['same_count_frame_rate']:.2f}%（不等于位置匹配成功）",
            transform=ax.transAxes, fontsize=12, color='#49576c')

    ax = axes[1, 2]
    ax.set_title('F  全 GT 定位成功率（包含漏检）', loc='left', pad=16)
    thresholds = [value for value in (1, 3, 5) if value <= cfg['evaluation_gate_m']]
    percent_bars(ax, [f'三维误差 ≤ {value} m' for value in thresholds],
                 [metrics['all_gt_success'][f'within_{value}m'] for value in thresholds], colors['tp'])
    ax.text(0, -.25, f"分母始终为全部 {metrics['gt_count']:,} 个 GT",
            transform=ax.transAxes, fontsize=12, color='#49576c')

    figure.text(.065, .048,
                f"判定：检测点与 GT 的三维距离 ≤ {cfg['evaluation_gate_m']:g} m，且通过一对一匹配。"
                '未匹配检测点记 FP，未匹配 GT 记 FN。', fontsize=14, color='#334155')
    figure.text(.065, .021,
                '注意：数量是逐帧累计的目标实例数；RMSE 排除了漏检和门槛外检测点，不能代表全部目标的定位精度。',
                fontsize=14, color='#9b3f43')
    record = dict(schema='fft_detection_overview_v1', frames=len(rows), episodes=len(episodes),
                  metrics=metrics, counts=count_stats, config=cfg, provenance=provenance)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.tmp.png')
    try:
        figure.savefig(temporary, dpi=160, metadata={'fft_detection_overview': json.dumps(record, sort_keys=True)})
        temporary.replace(destination)
    finally:
        plt.close(figure)
        temporary.unlink(missing_ok=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=WORKSPACE / 'data')
    parser.add_argument('--visualizations', type=Path,
                        default=WORKSPACE / 'results/BS_echo/fft_detection/visualizations')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    if not 1 <= args.workers <= 64:
        parser.error('workers must be in [1,64]')
    output = args.output or args.visualizations / 'FFT_DETECTION_SUMMARY_CN.png'
    if output.suffix.lower() != '.png':
        parser.error('output must be PNG')
    with (args.visualizations.parent / '.detection.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        rows, config, provenance = read_evaluations(args.visualizations, args.data_root, args.workers)
        report = render_overview(rows, config, provenance, output)
    print(json.dumps(dict(output=str(output), frames=report['frames'], episodes=report['episodes'],
                          counts=report['counts'], metrics=report['metrics']), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

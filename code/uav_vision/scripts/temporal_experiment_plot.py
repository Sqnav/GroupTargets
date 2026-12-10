"""Plot measured paired FP/FN counts; no threshold selection or inference."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('metrics', type=Path)
    args = parser.parse_args()
    report = json.loads(args.metrics.read_text())
    font_path = Path('/usr/share/fonts/wqy/wqy-microhei/wqy-microhei.ttc')
    if font_path.exists():
        plt.rcParams['font.family'] = FontProperties(fname=str(font_path)).get_name()
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 13})
    variants = ['official', 'persistent_high', 'persistent_low_recovery']
    labels = ['当前正式规则', '持久轨迹关联', '轨迹关联 + 低分框恢复']
    figure, axes = plt.subplots(1, 2, figsize=(15, 6))
    x = np.arange(len(variants))
    for axis, scope, title in zip(axes, ['all', 'validation'],
                                 ['全量 1,000 段 / 40,490 帧', '验证集 200 段 / 7,845 帧']):
        rows = [report['results'][scope]['metrics'][v]['relaxed'] for v in variants]
        for offset, key, name, color in [(-.19, 'fp', '误检 FP', '#d86a56'),
                                          (.19, 'fn', '漏检 FN', '#3879ac')]:
            bars = axis.bar(x + offset, [r[key] for r in rows], width=.36, label=name, color=color)
            axis.bar_label(bars, padding=4, fontsize=16, fontweight='bold')
        axis.set_xticks(x, labels, fontsize=11)
        axis.set_ylabel('错误目标次数（逐帧累计）')
        axis.set_title(title, fontsize=16, pad=12)
        axis.set_ylim(0, max(r[k] for r in rows for k in ['fp', 'fn']) * 1.25 + 1)
        axis.spines[['top', 'right']].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis='y', alpha=.2)
        axis.legend(frameon=False)
    figure.suptitle('时序检测机制实测对照', fontsize=22, y=.99)
    figure.text(.5, .025, '沿用现有错误图匹配标准；只用当前与过去帧；纯轨迹预测框计入检测数：0；未改正式结果',
                ha='center', fontsize=12)
    figure.tight_layout(rect=(0, .07, 1, .94))
    path = args.metrics.parent / 'TEMPORAL_DETECTION_COMPARISON_CN.png'
    figure.savefig(path, dpi=160)
    plt.close(figure)
    print(path)


if __name__ == '__main__':
    main()

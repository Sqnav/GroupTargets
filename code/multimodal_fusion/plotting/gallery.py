"""One picture directory for existing fusion evidence and localization outputs.

This entry never runs inference, calibration or training. Numerical sources and
old artifact-bound pictures remain read-only; this directory is a derived view.
"""
import argparse
from contextlib import contextmanager
import fcntl
import html
import json
import os
from pathlib import Path
import sys
from urllib.parse import quote

from ..scripts.common import atomic_json, sha_file
from ..scripts.query_radar import PROJECT, episode_name
from . import render
from .evidence import collect_diagnostics, render_shared
from .localization import render_localization

SCHEMA = 'fusion_visualization_gallery_v1'
TITLES = {'radar_queries': '成员雷达查询', 'query_diagnostics': '候选与证据诊断',
          'shared_evidence': '共享雷达证据', 'localization': '融合定位结果'}
STATUSES = {'complete': '已生成', 'partial': '部分已生成', 'pending': '等待上游结果', 'failed': '生成失败'}


def pending(reason):
    return dict(status='pending', images=[], reused=0, missing=0, pending=[reason])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    joint = PROJECT / 'results/joint_processing'
    for flag, default in [('output', joint/'radar_queries'), ('diagnostics-output', joint/'query_diagnostics'),
                          ('shared-output', joint/'shared_evidence'), ('localization-output', joint/'localization'),
                          ('visualizations-output', joint/'visualizations'), ('visual-root', PROJECT/'results/uav_vision')]:
        p.add_argument('--'+flag, default=str(default))
    p.add_argument('--data-root', '--protocol-data-root', dest='data_root', default=str(PROJECT/'data'))
    p.add_argument('--window', choices=('rectangular',), default='rectangular')
    p.add_argument('--episode', action='append', type=episode_name)
    p.add_argument('--frame', action='append', type=int)
    p.add_argument('--start', type=int, default=1)
    p.add_argument('--count', type=int)
    p.add_argument('--plot-workers', type=int, default=4)
    p.add_argument('--plot-episodes', type=int, default=5)
    p.add_argument('--plot-frames', type=int, default=3)
    p.add_argument('--all-visualizations', action='store_true')
    p.add_argument('--check-only', action='store_true')
    return p


@contextmanager
def read_lock(path):
    stream = Path(path).open('rb') if Path(path).is_file() else None
    try:
        if stream is not None:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        yield
    finally:
        if stream is not None:
            stream.close()


def render_queries(args, destination):
    root = Path(args.output)
    marker = root/'summary.json'
    if not marker.is_file():
        return pending('成员雷达查询尚未生成。')
    try:
        with read_lock(root/'.queries.lock'):
            if json.loads(marker.read_text()).get('status') != 'complete':
                return pending('成员雷达查询尚未完成，完成后再绘图。')
            arguments = ['--output', str(root), '--plot-output', str(destination),
                         '--plot-workers', str(args.plot_workers), '--plot-episodes', str(args.plot_episodes),
                         '--plot-frames', str(args.plot_frames), '--start', str(args.start)]
            for episode in args.episode or []:
                arguments += ['--episode', episode]
            for frame in args.frame or []:
                arguments += ['--frame', str(frame)]
            if args.count is not None:
                arguments += ['--count', str(args.count)]
            if args.all_visualizations:
                arguments.append('--all-visualizations')
            if args.check_only:
                arguments.append('--check-only')
            jobs, scope = render.visualization_plan(render.parser().parse_args(arguments))
            status = render.main(arguments)
            images = [job['png'] for job in jobs if Path(job['png']).is_file()]
            statistics = {}
            if not args.check_only and (destination/'summary.json').is_file():
                statistics = json.loads((destination/'summary.json').read_text()).get('statistics', {})
            return dict(status='complete' if status == 0 else 'partial', images=images,
                        reused=int(statistics.get('reused', 0)), missing=int(statistics.get('missing_or_stale', status != 0)),
                        pending=[] if not status else ['选定的成员查询图片缺失或已过期。'],
                        selection=scope, source_summary_sha256=sha_file(marker))
    except BlockingIOError:
        return pending('成员雷达查询正在写入，稍后重新绘图。')


def selected_episodes(args):
    if args.episode:
        return args.episode
    if args.start == 1 and args.count is None:
        return None
    names = sorted(p.name for p in (Path(args.output)/'rectangular').glob('episode_*')
                   if p.is_dir() and int(p.name.split('_')[-1]) >= args.start)
    if args.count is not None:
        names = names[:args.count]
    return names if args.all_visualizations else render.evenly_spaced(names, args.plot_episodes)


def aggregate(args):
    destination = Path(args.visualizations_output).resolve()
    sources = [Path(getattr(args, key)).resolve() for key in
               ('output', 'diagnostics_output', 'shared_output', 'localization_output', 'data_root', 'visual_root')]
    if any(destination.is_relative_to(source) or source.is_relative_to(destination) for source in sources):
        raise ValueError('Visualizations must use a separate directory from numerical data, weights and their parents')
    episodes = selected_episodes(args)
    sample = dict(plot_episodes=(2**31-1 if args.all_visualizations else args.plot_episodes),
                  plot_frames=(2**31-1 if args.all_visualizations else args.plot_frames),
                  episodes=episodes, frames=args.frame, check_only=args.check_only)
    tasks = {
        'radar_queries': lambda: render_queries(args, destination/'radar_queries'),
        'query_diagnostics': lambda: collect_diagnostics(args.diagnostics_output, destination/'query_diagnostics', check_only=args.check_only),
        'shared_evidence': lambda: render_shared(args.shared_output, destination/'shared_evidence', **sample),
        'localization': lambda: render_localization(args.localization_output, destination/'localization',
            data_root=args.data_root, visual_root=args.visual_root, query_root=args.output, **sample),
    }
    components = {}
    for name, task in tasks.items():
        try:
            components[name] = task()
        except (OSError, ValueError, KeyError, TypeError) as error:
            components[name] = dict(status='failed', images=[], reused=0, missing=0, pending=[], error=str(error))
        value = components[name]
        print(f'[visualizations] {TITLES[name]}: {value["status"]}; images={len(value["images"])}; '
              f'reused={value.get("reused", 0)}', flush=True)
        for reason in value.get('pending', []):
            print('  '+str(reason), flush=True)
        if value.get('error'):
            print('  '+value['error'], flush=True)
    images = sorted({str(Path(path).resolve()) for c in components.values() for path in c['images']})
    for path in images:
        if not Path(path).is_relative_to(destination):
            raise ValueError('Picture escaped the dedicated directory: '+path)
    statuses = {c['status'] for c in components.values()}
    status = ('failed' if 'failed' in statuses else 'complete' if statuses == {'complete'}
              else 'partial' if images else 'pending')
    return dict(schema=SCHEMA, status=status, components=components, images=images,
                output=str(destination), trained_network=False, numerical_inputs_modified=False,
                sampling=dict(episodes=args.plot_episodes, frames=args.plot_frames, all=args.all_visualizations,
                              episode_filter=args.episode, frame_filter=args.frame),
                artifacts_sha256={str(Path(p).relative_to(destination)): sha_file(p) for p in images})


def write_index(destination, result):
    destination = Path(destination)
    parts = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1"><title>融合定位可视化</title>',
        '<style>body{font:17px system-ui,sans-serif;margin:32px auto;padding:0 20px;max-width:1500px;background:#f5f7fa;color:#18212b}'
        'h1{font-size:30px}h2{margin-top:36px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:18px}'
        'figure{background:white;margin:0;padding:12px;border:1px solid #d6dee8;border-radius:10px}'
        'img{width:100%;height:310px;object-fit:contain}figcaption{overflow-wrap:anywhere;font-size:14px}'
        '.state{font-size:15px;color:#526172}.note{padding:12px;background:#eaf0f7}a{color:#1758a8}</style>',
        '<h1>融合定位可视化</h1>',
        f'<p>当前图像：{len(result["images"])} 张 · 状态：{html.escape(STATUSES.get(result["status"], result["status"]))}</p>',
        '<p class="note">点击图片查看原图。默认抽取 5 段航迹、每段 3 帧；统计总图按完整评价数据计算。'
        '缺少上游结果的类别会标记等待，训练结束后可重新运行同一脚本补齐。</p>']
    for name, component in result['components'].items():
        parts.append(f'<h2>{html.escape(TITLES[name])}</h2><p class="state">'
                     f'{html.escape(STATUSES.get(component["status"], component["status"]))}</p>')
        for text in component.get('pending', []) + ([component['error']] if component.get('error') else []):
            parts.append('<p>'+html.escape(str(text))+'</p>')
        parts.append('<div class="grid">')
        for path in component['images']:
            relative = str(Path(path).resolve().relative_to(destination.resolve()))
            href = quote(relative, safe='/')
            parts.append(f'<figure><a href="{href}"><img loading="lazy" src="{href}" alt="{html.escape(relative)}"></a>'
                         f'<figcaption>{html.escape(relative)}</figcaption></figure>')
        parts.append('</div>')
    parts.append('</html>')
    path = destination/'index.html'
    temporary = path.with_name(path.name+f'.{os.getpid()}.tmp')
    try:
        temporary.write_text('\n'.join(parts), encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    p = parser()
    # Workflow may pass numerical-stage flags; only the explicitly parsed
    # paths and plot options are used here, never forwarded to numerical code.
    args, _ = p.parse_known_args(argv)
    if min(args.plot_workers, args.plot_episodes, args.plot_frames, args.start) < 1 or (args.count is not None and args.count < 1):
        p.error('Plot workers, sample sizes, start and count must be positive')
    destination = Path(args.visualizations_output).resolve()
    # Validate the destination before creating anything.
    for key in ('output', 'diagnostics_output', 'shared_output', 'localization_output', 'data_root', 'visual_root'):
        source = Path(getattr(args, key)).resolve()
        if destination.is_relative_to(source) or source.is_relative_to(destination):
            raise ValueError('Visualizations require a separate output directory: '+str(destination))
    lock = None
    try:
        if not args.check_only:
            destination.mkdir(parents=True, exist_ok=True)
        lock_path = destination/'.gallery.lock'
        if not args.check_only or lock_path.is_file():
            lock = lock_path.open('rb' if args.check_only else 'a+b')
            fcntl.flock(lock, (fcntl.LOCK_SH if args.check_only else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        result = aggregate(args)
        if not args.check_only:
            write_index(destination, result)
            atomic_json(destination/'summary.json', result)
        print('[visualizations] '+str(destination/'index.html')+' | '+result['status'], flush=True)
        if result['status'] == 'failed':
            return 2
        return int(args.check_only and result['status'] != 'complete')
    except BlockingIOError:
        raise ValueError('Another process is updating the visualization directory; retry after it finishes') from None
    finally:
        if lock is not None:
            lock.close()


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        print('[visualizations] '+str(error), file=sys.stderr, flush=True)
        raise SystemExit(2)

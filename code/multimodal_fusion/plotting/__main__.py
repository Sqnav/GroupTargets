"""One entry point: validate/produce queries, then render their diagnostics."""
import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--visualize-only', action='store_true')
    mode.add_argument('--no-visualizations', action='store_true')
    parser.add_argument('--diagnostics-only',action='store_true')
    parser.add_argument('--no-diagnostics',action='store_true')
    parser.add_argument('--diagnostics-workers',type=int,default=8)
    for name in ('diagnostics-output','diagnostics-config','diagnostics-data-root','diagnostics-splits','observer-output'):
        parser.add_argument('--'+name)
    parser.add_argument('--plot-workers', type=int, default=4)
    parser.add_argument('--plot-episodes',type=int)
    parser.add_argument('--plot-frames',type=int)
    parser.add_argument('--all-visualizations',action='store_true')
    options, query_args = parser.parse_known_args(argv)
    if options.plot_workers < 1:
        parser.error('--plot-workers must be positive')
    if any(value is not None and value<1 for value in (options.plot_episodes,options.plot_frames)):
        parser.error('--plot-episodes and --plot-frames must be positive')
    if options.diagnostics_workers<1:parser.error('--diagnostics-workers must be positive')
    if options.diagnostics_only and (options.visualize_only or options.no_diagnostics):parser.error('Conflicting diagnostics-only mode')
    from ..scripts.query_radar import main as query_main
    if any(arg in ('--help', '-h') for arg in query_args):
        try:
            query_main(query_args)
        except SystemExit as error:
            if error.code not in (None,0):raise
        print('\nVisualization options:')
        print('  --visualize-only     Render existing query files without running the query stage')
        print('  --no-visualizations  Run the numerical query stage only')
        print('  --plot-workers N     CPU plot workers (default: 4)')
        print('  --plot-episodes N    Evenly spaced episode sample (default: 5)')
        print('  --plot-frames N      Evenly spaced frames per episode (default: 3)')
        print('  --all-visualizations Explicitly render all frames in the selected scope')
        print('  Default: D1 queries -> observer CPI queries + D2 analysis -> sampled D1 images.')
        print('  --diagnostics-only   Observer CPI queries + D2 analysis from existing D1, no training')
        print('  --no-diagnostics     Skip D2, retain the original D1 workflow')
        print('  --diagnostics-workers N   CPU episode workers for D2 (default: 8)')
        print('  --diagnostics-output DIR  D2 results; --observer-output DIR sets observer query results')
        return 0
    if not options.visualize_only and not options.diagnostics_only:
        result = query_main(query_args)
        if result:return result
    if not options.visualize_only and not options.no_diagnostics:
        from ..diagnostics.run import main as diagnostics_main
        diagnostic_args=[*query_args,'--diagnostics-workers',str(options.diagnostics_workers)]
        for name in ('diagnostics_output','diagnostics_config','diagnostics_data_root','diagnostics_splits','observer_output'):
            value=getattr(options,name)
            if value is not None:diagnostic_args.extend(['--'+name.replace('_','-'),value])
        if options.no_visualizations:diagnostic_args.append('--no-plots')
        result=diagnostics_main(diagnostic_args)
        if result:return result
    if options.diagnostics_only or options.no_visualizations:return 0
    from .render import main as render_main
    plot_args=[*query_args,'--plot-workers',str(options.plot_workers)]
    for name in ('plot_episodes','plot_frames'):
        value=getattr(options,name)
        if value is not None:plot_args.extend(['--'+name.replace('_','-'),str(value)])
    if options.all_visualizations:plot_args.append('--all-visualizations')
    return render_main(plot_args)


if __name__ == '__main__':
    try:
        raise SystemExit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, TypeError) as error:
        print('[visualization] Error: '+str(error),file=sys.stderr,flush=True)
        raise SystemExit(2)

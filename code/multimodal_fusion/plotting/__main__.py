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
    parser.add_argument('--shared-only',action='store_true')
    parser.add_argument('--no-shared-evidence',action='store_true')
    parser.add_argument('--shared-workers',type=int,default=8)
    parser.add_argument('--physical-audit-frames',type=int,default=6)
    for name in ('shared-output','shared-config','shared-splits','protocol-output','protocol-data-root','protocol-splits','sigma-oof-root'):
        parser.add_argument('--'+name)
    parser.add_argument('--diagnostics-workers',type=int,default=8)
    for name in ('diagnostics-output','diagnostics-config','diagnostics-data-root','diagnostics-splits','observer-output'):
        parser.add_argument('--'+name)
    parser.add_argument('--plot-workers', type=int, default=4)
    parser.add_argument('--plot-output',help='Separate output directory for D1 pictures')
    parser.add_argument('--plot-episodes',type=int)
    parser.add_argument('--plot-frames',type=int)
    parser.add_argument('--all-visualizations',action='store_true')
    options, query_args = parser.parse_known_args(argv)
    if options.plot_workers < 1:
        parser.error('--plot-workers must be positive')
    if any(value is not None and value<1 for value in (options.plot_episodes,options.plot_frames)):
        parser.error('--plot-episodes and --plot-frames must be positive')
    if options.diagnostics_workers<1:parser.error('--diagnostics-workers must be positive')
    if options.shared_workers<1:parser.error('--shared-workers must be positive')
    if options.diagnostics_only and (options.visualize_only or options.no_diagnostics):parser.error('Conflicting diagnostics-only mode')
    if options.shared_only and (options.visualize_only or options.diagnostics_only or options.no_shared_evidence):parser.error('Conflicting shared-only mode')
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
        print('  --plot-output DIR    Separate directory for member query pictures')
        print('  --plot-episodes N    Evenly spaced episode sample (default: 5)')
        print('  --plot-frames N      Evenly spaced frames per episode (default: 3)')
        print('  --all-visualizations Explicitly render all frames in the selected scope')
        print('  Default: input protocol -> D1 -> observer + D2 -> shared evidence -> sampled images.')
        print('  --diagnostics-only   Observer CPI queries + D2 analysis from existing D1, no training')
        print('  --no-diagnostics     Skip D2, retain the original D1 workflow')
        print('  --diagnostics-workers N   CPU episode workers for D2 (default: 8)')
        print('  --diagnostics-output DIR  D2 results; --observer-output DIR sets observer query results')
        print('  --shared-only        Build shared evidence from existing D1 + observer results')
        print('  --no-shared-evidence  Skip Phase E; --shared-workers N sets CPU workers (default: 8)')
        print('  --shared-output DIR / --shared-config FILE / --shared-splits FILE')
        print('  --protocol-output DIR / --protocol-data-root DIR / --protocol-splits FILE')
        print('  --sigma-oof-root DIR  Fit sigma only from compatible TRAIN depth-head OOF exports')
        return 0
    protocol_args=[*query_args,'--physical-audit-frames',str(options.physical_audit_frames)]
    for name in ('protocol_output','protocol_data_root','protocol_splits','sigma_oof_root'):
        value=getattr(options,name)
        if value is not None:protocol_args.extend(['--'+name.replace('_','-'),value])
    if not options.visualize_only:
        from ..protocol.run import main as protocol_main
        result=protocol_main(protocol_args)
        if result:return result
        from pathlib import Path
        from ..scripts.query_radar import PROJECT
        protocol_output=Path(options.protocol_output or PROJECT/'results/joint_processing/input_protocol')
        certificate=protocol_output/'sigma_calibration.json'
        if certificate.is_file() and '--sigma-calibration-file' not in query_args:
            query_args=[*query_args,'--sigma-calibration-file',str(certificate)]
        if options.diagnostics_only or options.shared_only:
            import json
            from ..protocol.calibration import validate_sigma_binding
            probe=argparse.ArgumentParser(add_help=False)
            probe.add_argument('--output',default=str(PROJECT/'results/joint_processing/radar_queries'))
            source,_=probe.parse_known_args(query_args)
            manifest_path=protocol_output/'manifest.json'
            if manifest_path.is_file():
                validate_sigma_binding(json.loads((Path(source.output)/'summary.json').read_text()),json.loads(manifest_path.read_text()))
    if not options.visualize_only and not options.diagnostics_only and not options.shared_only:
        result = query_main(query_args)
        if result:return result
    if not options.visualize_only and not options.no_diagnostics and not options.shared_only:
        from ..diagnostics.run import main as diagnostics_main
        diagnostic_args=[*query_args,'--diagnostics-workers',str(options.diagnostics_workers)]
        for name in ('diagnostics_output','diagnostics_config','diagnostics_data_root','diagnostics_splits','observer_output'):
            value=getattr(options,name)
            if value is not None:diagnostic_args.extend(['--'+name.replace('_','-'),value])
        if options.no_visualizations:diagnostic_args.append('--no-plots')
        result=diagnostics_main(diagnostic_args)
        if result:return result
    if not options.visualize_only and not options.diagnostics_only and not options.no_shared_evidence and (not options.no_diagnostics or options.shared_only):
        from ..shared_evidence.run import main as shared_main
        shared_args=[*query_args,'--shared-workers',str(options.shared_workers),'--frozen-input-manifest',str(protocol_output/'manifest.json')]
        for name in ('shared_output','shared_config','shared_splits','observer_output'):
            value=getattr(options,name)
            if value is not None:shared_args.extend(['--'+name.replace('_','-'),value])
        if options.no_visualizations:shared_args.append('--no-shared-plots')
        result=shared_main(shared_args)
        if result:return result
    if options.diagnostics_only or options.shared_only or options.no_visualizations:return 0
    from .render import main as render_main
    plot_args=[*query_args,'--plot-workers',str(options.plot_workers)]
    if options.plot_output is not None:plot_args+=['--plot-output',options.plot_output]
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

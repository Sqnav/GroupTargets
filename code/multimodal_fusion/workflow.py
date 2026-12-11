"""Run continuous GS-JEM from frozen vision/group observations and native radar."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


PROJECT = Path(__file__).resolve().parents[2]
MODULE = 'multimodal_fusion.gs_jem.run'
DEFAULT_OUTPUT = PROJECT/'results/joint_processing/localization/GS_JEM_CONTINUOUS'


def launch(module, args, device, resource_args, check=False):
    command = [sys.executable, '-B', '-u', '-m', module, *args]
    if check:
        return subprocess.call(command+['--check-only'])
    kind = 'cpu' if device == 'cpu' else 'training'
    return subprocess.call([sys.executable, '-B', str(PROJECT/'code/runtime_resources.py'),
                            '--kind', kind, '--', *command, *resource_args])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=('gs_jem',), default='gs_jem', help=argparse.SUPPRESS)
    p.add_argument('--baseline-root', default=str(PROJECT/'results/joint_processing/localization'),
                   help='Frozen B2 weights for paired evaluation only')
    p.add_argument('--output', default=str(PROJECT/'results/joint_processing/radar_queries'),
                   help='Existing query results for frozen B2 evaluation only')
    p.add_argument('--shared-output', default=str(PROJECT/'results/joint_processing/shared_evidence'),
                   help='Existing shared evidence for frozen B2 evaluation only')
    p.add_argument('--visual-root', default=str(PROJECT/'results/uav_vision'))
    p.add_argument('--data-root', '--protocol-data-root', dest='data_root', default=str(PROJECT/'data'))
    p.add_argument('--splits', '--protocol-splits', dest='splits',
                   default=str(PROJECT/'code/uav_vision/configs/dataset_split.json'))
    p.add_argument('--radar-root', default=str(PROJECT/'results/BS_echo/radar_spectra'))
    p.add_argument('--sigma-calibration-file', help='Existing TRAIN-only visual uncertainty calibration')
    p.add_argument('--sigma-output', default=str(PROJECT/'results/joint_processing/input_protocol/train_oof_calibration'),
                   help=argparse.SUPPRESS)
    p.add_argument('--protocol-output', default=str(PROJECT/'results/joint_processing/input_protocol'),
                   help=argparse.SUPPRESS)
    p.add_argument('--frozen-input-manifest', help=argparse.SUPPRESS)
    p.add_argument('--localization-config', default=str(PROJECT/'code/multimodal_fusion/configs/gs_jem.json'))
    p.add_argument('--localization-output', default=str(DEFAULT_OUTPUT))
    p.add_argument('--training-window', choices=('rectangular',), default='rectangular')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    for name in ('epochs', 'batch-size', 'max-episodes-per-split', 'loader-workers',
                 'tensor-cache-workers', 'log-every-batches'):
        p.add_argument('--'+name, type=int)
    p.add_argument('--learning-rate', type=float)
    p.add_argument('--parallel-mode', choices=('single', 'ddp'))
    for name in ('gpus', 'gpu-count', 'gpu-max-util', 'gpu-min-free-gib', 'gpu-timeout', 'gpu-poll-seconds'):
        p.add_argument('--'+name)
    p.add_argument('--resource-plan', action='store_true')
    p.add_argument('--check-only', action='store_true', help='Check completed results without starting training')
    p.add_argument('--visualize-only', action='store_true', help='Generate/check the continuous GS-JEM plots')
    p.add_argument('--train-only', action='store_true', help='Compatibility alias: frozen inputs are always used directly')
    # Older callers pass these flags. GS-JEM itself owns its bounded report plots.
    p.add_argument('--no-plots', '--no-visualizations', dest='no_plots', action='store_true', help=argparse.SUPPRESS)
    return p


def main(argv=None):
    p = parser()
    opts = p.parse_args(argv)
    if opts.visualize_only:
        if opts.train_only or opts.no_plots or opts.resource_plan:
            p.error('--visualize-only conflicts with training/resource/no-plots options')
        arguments = ['--root', opts.localization_output]
        if opts.check_only:
            arguments += ['--check-only']
        return subprocess.call([sys.executable, '-B', '-m', 'multimodal_fusion.gs_jem.visualize', *arguments])

    parallel_mode = opts.parallel_mode
    if parallel_mode is None:
        parallel_mode = json.loads(Path(opts.localization_config).read_text()).get('parallel_mode', 'ddp')
    if parallel_mode not in ('ddp', 'single'):
        p.error('Continuous GS-JEM supports parallel_mode ddp or single')
    resources = []
    for key in ('gpus', 'gpu_count', 'gpu_max_util', 'gpu_min_free_gib', 'gpu_timeout', 'gpu_poll_seconds'):
        value = getattr(opts, key)
        if value is not None:
            resources += ['--'+key.replace('_', '-'), value]
    if parallel_mode == 'single' and opts.gpus is None and opts.gpu_count is None:
        resources += ['--gpu-count', '1']

    arguments = ['--output', opts.output, '--shared-output', opts.shared_output,
                 '--visual-root', opts.visual_root, '--data-root', opts.data_root, '--splits', opts.splits,
                 '--frozen-input-manifest', opts.frozen_input_manifest or str(Path(opts.protocol_output)/'manifest.json'),
                 '--window', opts.training_window, '--device', opts.device,
                 '--parallel-mode', parallel_mode, '--localization-config', opts.localization_config,
                 '--localization-output', opts.localization_output, '--baseline-root', opts.baseline_root,
                 '--radar-root', opts.radar_root, '--sigma-calibration-file',
                 opts.sigma_calibration_file or str(Path(opts.sigma_output)/'sigma_calibration.json')]
    for key in ('epochs', 'batch_size', 'learning_rate', 'max_episodes_per_split', 'loader_workers',
                'tensor_cache_workers', 'log_every_batches'):
        value = getattr(opts, key)
        if value is not None:
            arguments += ['--'+key.replace('_', '-'), str(value)]
    if opts.resource_plan:
        if opts.check_only:
            p.error('--resource-plan conflicts with --check-only')
        return launch(MODULE, arguments, opts.device, [*resources, '--resource-plan'])

    print('[workflow] 连续 GS-JEM：冻结视觉与群状态 + 原生 HDF5 → 连续射线采样 → Individual / Full 训练 → 四模型对比。', flush=True)
    print('[workflow] 新模型不读取五候选或 Phase E；旧查询只用于冻结 B2 的验证对比。', flush=True)
    status = launch(MODULE, arguments, opts.device, [], check=True)
    if status not in (0, 1) or opts.check_only:
        return status
    if status:
        status = launch(MODULE, arguments, opts.device, resources)
        if status:
            return status
    print('[visualizations] '+str(Path(opts.localization_output)/'visualizations'), flush=True)
    print('[workflow] 融合定位已完成并校验，流程结束：'+opts.localization_output, flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as error:
        print('[workflow] '+str(error), file=sys.stderr, flush=True)
        raise SystemExit(2)

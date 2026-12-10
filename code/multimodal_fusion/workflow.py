"""Fusion localization only: prepare inputs -> shared evidence -> B1/B2 evaluation."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from .scripts.query_radar import PROJECT


WORLD_OPTIONS = {
    '--world-model-only', '--g1-only', '--dynamics-only', '--learning-output',
    '--learning-config', '--fusion-oof-root', '--fusion-oof-folds', '--fusion-oof-epochs',
    '--dynamics-epochs', '--dynamics-batch-size', '--dynamics-learning-rate',
    '--dynamics-loader-workers', '--world-config', '--world-output', '--world-model-variant',
}
REMOVED_EXPERIMENT_OPTIONS = {
    '--depth-diagnostics-only', '--h1-only', '--depth-diagnostics-output',
    '--depth-diagnostics-config', '--depth-diagnostics-workers',
    '--h2-only', '--continuous-range-only', '--h2-output', '--h2-config', '--h2-workers',
    '--h25-only', '--identifiability-only', '--h25-output', '--h25-config', '--h25-workers',
}


def validate_fusion_scope(argv):
    """Reject removed stages before parse_known_args can forward/ignore them."""
    for value in argv:
        flag=value.split('=',1)[0]
        if flag in WORLD_OPTIONS:
            raise ValueError(f'{flag} 不属于融合定位入口；世界模型请单独运行 bash code/world_model/run_start.sh')
        if flag in REMOVED_EXPERIMENT_OPTIONS:
            raise ValueError(f'{flag} 对应的 H1/H2/H2.5 旧实验代码已删除；此入口只执行融合定位。')


def launch(module,args,device,resource_args,check=False):
    command=[sys.executable,'-B','-u','-m',module,*args]
    if check:return subprocess.call(command+['--check-only'])
    kind='cpu' if device=='cpu' else 'training'
    return subprocess.call([sys.executable,'-B',str(PROJECT/'code/runtime_resources.py'),'--kind',kind,'--',*command,*resource_args])


def has_frozen_localization(root):
    return (Path(root)/'complete.json').is_file()


def recover_frozen_inputs(arguments,check=False):
    from .frozen_inputs import main as recover
    return recover([*arguments,*(['--check-only'] if check else [])])


def prepare_parallel_resume(output,mode):
    from .parallel_resume import prepare
    return prepare(output,mode)


def render_gallery(arguments,check=False):
    python=os.environ.get('MULTIMODAL_EVIDENCE_PYTHON',os.environ.get('ECHO_PROCESSING_PYTHON','/opt/anaconda3/bin/python'))
    return subprocess.call([python,'-B','-u','-m','multimodal_fusion.plotting.gallery',
                            *arguments,*(['--check-only'] if check and '--check-only' not in arguments else [])])


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    validate_fusion_scope(argv)
    p=argparse.ArgumentParser(description=__doc__,add_help=False)
    p.add_argument('--queries-only',action='store_true',help='Prepare D1/D2/E only, without calibration training or B1/B2')
    p.add_argument('--train-only',action='store_true',help='Use already prepared shared evidence')
    # Accept old opt-out flags without forwarding them: fusion always stops here.
    p.add_argument('--no-world-model',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--no-depth-diagnostics',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--localization-config');p.add_argument('--localization-output')
    p.add_argument('--visualizations-output',default=str(PROJECT/'results/joint_processing/visualizations'),
                   help='One directory for evidence, diagnostic and localization pictures')
    p.add_argument('--epochs',type=int);p.add_argument('--batch-size',type=int);p.add_argument('--learning-rate',type=float)
    p.add_argument('--max-episodes-per-split',type=int);p.add_argument('--loader-workers',type=int)
    p.add_argument('--parallel-mode',choices=('single','data_parallel','ddp'))
    p.add_argument('--tensor-cache-workers',type=int);p.add_argument('--log-every-batches',type=int)
    p.add_argument('--training-window',choices=('rectangular',),default='rectangular')
    p.add_argument('--oof-epochs',type=int,default=50);p.add_argument('--oof-folds',type=int,default=5)
    p.add_argument('--sigma-output',default=str(PROJECT/'results/joint_processing/input_protocol/train_oof_calibration'))
    for name in ('gpus','gpu-count','gpu-max-util','gpu-min-free-gib','gpu-timeout','gpu-poll-seconds'):p.add_argument('--'+name)
    p.add_argument('--resource-plan',action='store_true')
    opts,queries=p.parse_known_args(argv)
    gallery_args=[*queries,'--visualizations-output',opts.visualizations_output,
                  '--localization-output',opts.localization_output or str(PROJECT/'results/joint_processing/localization')]
    check_only='--check-only' in queries
    pictures_enabled=not any(flag in queries for flag in ('--no-visualizations','--no-plots'))
    evidence_python=os.environ.get('MULTIMODAL_EVIDENCE_PYTHON',os.environ.get('ECHO_PROCESSING_PYTHON','/opt/anaconda3/bin/python'))
    def evidence_main(arguments):
        return subprocess.call([evidence_python,'-B','-u','-m','multimodal_fusion.plotting',*arguments])
    if '-h' in queries or '--help' in queries:
        p.print_help()
        print('\n--visualize-only creates/reuses the unified picture gallery without training.')
        print('\nEvidence options:')
        return evidence_main(['--help'])
    modes=('--visualize-only','--diagnostics-only','--shared-only','--no-diagnostics','--no-shared-evidence')
    evidence_only=opts.queries_only or any(m in queries for m in modes)
    if opts.train_only and evidence_only:raise ValueError('train-only conflicts with evidence-only options')
    if '--visualize-only' in queries:
        if not pictures_enabled:raise ValueError('visualize-only conflicts with no-visualizations/no-plots')
        return render_gallery(gallery_args,check=check_only)
    if evidence_only:
        status=evidence_main([*queries,'--plot-output',str(Path(opts.visualizations_output)/'radar_queries')])
        if status or check_only or not pictures_enabled:return status
        return render_gallery(gallery_args)
    probe=argparse.ArgumentParser(add_help=False)
    for name,default in [('visual-root',PROJECT/'results/uav_vision'),('output',PROJECT/'results/joint_processing/radar_queries'),
        ('shared-output',PROJECT/'results/joint_processing/shared_evidence'),('protocol-output',PROJECT/'results/joint_processing/input_protocol'),
        ('protocol-data-root',PROJECT/'data'),('protocol-splits',PROJECT/'code/uav_vision/configs/dataset_split.json')]:probe.add_argument('--'+name,default=str(default))
    probe.add_argument('--check-only',action='store_true')
    probe.add_argument('--no-plots',action='store_true')
    probe.add_argument('--episode',action='append');probe.add_argument('--frame',action='append');probe.add_argument('--count');probe.add_argument('--start')
    inputs,_=probe.parse_known_args(queries)
    if any(getattr(inputs,k) is not None for k in ('episode','frame','count','start')):
        raise ValueError('Partial evidence selection requires --queries-only; training uses episode split manifests')
    resources=[]
    for key in ('gpus','gpu_count','gpu_max_util','gpu_min_free_gib','gpu_timeout','gpu_poll_seconds'):
        value=getattr(opts,key)
        if value is not None:resources+=['--'+key.replace('_','-'),value]
    localization_resources=list(resources)
    parallel_mode=opts.parallel_mode
    if parallel_mode is None:
        import json
        config_path=opts.localization_config or PROJECT/'code/multimodal_fusion/configs/training.json'
        parallel_mode=json.loads(Path(config_path).read_text()).get('parallel_mode','ddp')
    if parallel_mode=='single' and opts.gpus is None and opts.gpu_count is None:
        localization_resources+=['--gpu-count','1']
    opts.parallel_mode=parallel_mode
    localization_root=opts.localization_output or str(PROJECT/'results/joint_processing/localization')
    if parallel_mode=='data_parallel':
        print('[training] data_parallel 已迁移为 DDP。',flush=True)
        opts.parallel_mode=parallel_mode='ddp'
    trainer_module='multimodal_fusion.training.run'
    if opts.localization_config is None:
        opts.localization_config=str(PROJECT/'code/multimodal_fusion/configs/training.json')
    frozen_arguments=['--localization-root',localization_root,'--query-root',inputs.output,
        '--shared-root',inputs.shared_output,'--visual-root',inputs.visual_root,'--data-root',inputs.protocol_data_root,
        '--splits',inputs.protocol_splits]
    def localization_arguments():
        arguments=['--output',inputs.output,'--shared-output',inputs.shared_output,'--visual-root',inputs.visual_root,
            '--data-root',inputs.protocol_data_root,'--splits',inputs.protocol_splits,
            '--frozen-input-manifest',str(Path(inputs.protocol_output)/'manifest.json'),
            '--window',opts.training_window,'--device',opts.device]
        for key in ('localization_config','localization_output','epochs','batch_size','learning_rate','max_episodes_per_split','loader_workers','parallel_mode','tensor_cache_workers','log_every_batches'):
            value=getattr(opts,key)
            if value is not None:arguments+=['--'+key.replace('_','-'),str(value)]
        return arguments
    def finish_localization():
        if pictures_enabled and not inputs.check_only:
            status=render_gallery(gallery_args)
            if status:return status
        print('[workflow] 融合定位已完成并校验，流程结束：'+localization_root,flush=True)
        return 0
    if opts.resource_plan:
        return launch(trainer_module,['--device',opts.device],opts.device,[*localization_resources,'--resource-plan'])
    print('[workflow] 融合定位：输入准备 → 雷达查询与共享证据 → B1/B2 训练和评估；完成后停止。',flush=True)
    if has_frozen_localization(localization_root):
        status=recover_frozen_inputs(frozen_arguments,check=inputs.check_only)
        if status:return status
        status=launch(trainer_module,localization_arguments(),opts.device,[],check=True)
        if status not in (0,1):return status
        if not status:
            print('[workflow] 已完成的联合定位与输入已校验；跳过上游准备和原模型训练。',flush=True)
            return finish_localization()
    if not opts.train_only:
        sigma_args=['--visual-root',inputs.visual_root,'--splits',inputs.protocol_splits,'--sigma-output',opts.sigma_output,
            '--oof-epochs',str(opts.oof_epochs),'--oof-folds',str(opts.oof_folds),'--device',opts.device]
        status=launch('multimodal_fusion.protocol.prepare_sigma',sigma_args,opts.device,[],check=True)
        if status not in (0,1):return status
        if status and inputs.check_only:return status
        if status:
            status=launch('multimodal_fusion.protocol.prepare_sigma',sigma_args,opts.device,resources)
            if status:return status
        status=evidence_main([*queries,'--sigma-calibration-file',str(Path(opts.sigma_output)/'sigma_calibration.json'),
                              '--plot-output',str(Path(opts.visualizations_output)/'radar_queries')])
        if status:return status
        if pictures_enabled and not inputs.check_only:
            status=render_gallery(gallery_args)
            if status:return status
    if has_frozen_localization(localization_root):
        status=recover_frozen_inputs(frozen_arguments,check=inputs.check_only)
        if status:return status
    train_args=localization_arguments()
    status=launch(trainer_module,train_args,opts.device,[],check=True)
    if status not in (0,1):return status
    if status and inputs.check_only:return status
    if status:
        status=launch(trainer_module,train_args,opts.device,localization_resources)
        if status:return status
    return finish_localization()


if __name__=='__main__':
    try:raise SystemExit(main())
    except (OSError,ValueError,KeyError) as error:
        print('[workflow] '+str(error),file=sys.stderr,flush=True);raise SystemExit(2)

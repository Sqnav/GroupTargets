"""One launch: evidence -> localization -> G1 -> conditional fusion OOF -> G2."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from .scripts.query_radar import PROJECT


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


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    p=argparse.ArgumentParser(description=__doc__,add_help=False)
    p.add_argument('--queries-only',action='store_true',help='Prepare D1/D2/E only, without calibration training or B1/B2')
    p.add_argument('--train-only',action='store_true',help='Use already prepared shared evidence')
    p.add_argument('--world-model-only',action='store_true',help='Run G1 then G2 from completed, frozen Phase F predictions')
    p.add_argument('--g1-only',action='store_true',help='Stop world modeling after deterministic G1')
    p.add_argument('--dynamics-only',action='store_true',help='Prepare conditional fusion OOF and train/evaluate G2')
    p.add_argument('--learning-output');p.add_argument('--learning-config');p.add_argument('--fusion-oof-root')
    p.add_argument('--fusion-oof-folds',type=int,default=5);p.add_argument('--fusion-oof-epochs',type=int)
    p.add_argument('--dynamics-epochs',type=int);p.add_argument('--dynamics-batch-size',type=int)
    p.add_argument('--dynamics-learning-rate',type=float)
    p.add_argument('--dynamics-loader-workers',type=int)
    p.add_argument('--no-world-model',action='store_true',help='Stop after Phase F localization')
    p.add_argument('--world-config');p.add_argument('--world-output')
    p.add_argument('--world-model-variant',choices=('B1','B2'),default='B2')
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--localization-config');p.add_argument('--localization-output')
    p.add_argument('--epochs',type=int);p.add_argument('--batch-size',type=int);p.add_argument('--learning-rate',type=float)
    p.add_argument('--max-episodes-per-split',type=int);p.add_argument('--loader-workers',type=int)
    p.add_argument('--training-window',choices=('rectangular','hann'),default='hann')
    p.add_argument('--oof-epochs',type=int,default=50);p.add_argument('--oof-folds',type=int,default=5)
    p.add_argument('--sigma-output',default=str(PROJECT/'results/joint_processing/input_protocol/train_oof_calibration'))
    for name in ('gpus','gpu-count','gpu-max-util','gpu-min-free-gib','gpu-timeout','gpu-poll-seconds'):p.add_argument('--'+name)
    p.add_argument('--resource-plan',action='store_true')
    opts,queries=p.parse_known_args(argv)
    evidence_python=os.environ.get('MULTIMODAL_EVIDENCE_PYTHON',os.environ.get('ECHO_PROCESSING_PYTHON','/opt/anaconda3/bin/python'))
    def evidence_main(arguments):
        return subprocess.call([evidence_python,'-B','-u','-m','multimodal_fusion.plotting',*arguments])
    if '-h' in queries or '--help' in queries:
        p.print_help();print('\nEvidence options:')
        return evidence_main(['--help'])
    modes=('--visualize-only','--diagnostics-only','--shared-only','--no-diagnostics','--no-shared-evidence')
    evidence_only=opts.queries_only or any(m in queries for m in modes)
    if opts.train_only and evidence_only:raise ValueError('train-only conflicts with evidence-only options')
    if opts.world_model_only and (opts.train_only or evidence_only or opts.no_world_model or opts.resource_plan):
        raise ValueError('world-model-only cannot be combined with training/evidence-only or resource-plan options')
    if opts.dynamics_only and (opts.train_only or evidence_only or opts.no_world_model or opts.g1_only):
        raise ValueError('dynamics-only conflicts with training/evidence-only or g1-only options')
    if evidence_only:
        return evidence_main(queries)
    probe=argparse.ArgumentParser(add_help=False)
    for name,default in [('visual-root',PROJECT/'results/uav_vision'),('output',PROJECT/'results/joint_processing/radar_queries'),
        ('shared-output',PROJECT/'results/joint_processing/shared_evidence'),('protocol-output',PROJECT/'results/joint_processing/input_protocol'),
        ('protocol-data-root',PROJECT/'data'),('protocol-splits',PROJECT/'code/uav_vision/configs/dataset_split.json')]:probe.add_argument('--'+name,default=str(default))
    probe.add_argument('--check-only',action='store_true')
    probe.add_argument('--episode',action='append');probe.add_argument('--frame',action='append');probe.add_argument('--count');probe.add_argument('--start')
    inputs,_=probe.parse_known_args(queries)
    if any(getattr(inputs,k) is not None for k in ('episode','frame','count','start')):
        raise ValueError('Partial evidence selection requires --queries-only; training uses episode split manifests')
    resources=[]
    for key in ('gpus','gpu_count','gpu_max_util','gpu_min_free_gib','gpu_timeout','gpu_poll_seconds'):
        value=getattr(opts,key)
        if value is not None:resources+=['--'+key.replace('_','-'),value]
    localization_root=opts.localization_output or str(PROJECT/'results/joint_processing/localization')
    frozen_arguments=['--localization-root',localization_root,'--query-root',inputs.output,
        '--shared-root',inputs.shared_output,'--visual-root',inputs.visual_root,'--data-root',inputs.protocol_data_root,
        '--splits',inputs.protocol_splits]
    def localization_arguments():
        arguments=['--output',inputs.output,'--shared-output',inputs.shared_output,'--visual-root',inputs.visual_root,
            '--data-root',inputs.protocol_data_root,'--splits',inputs.protocol_splits,
            '--frozen-input-manifest',str(Path(inputs.protocol_output)/'manifest.json'),
            '--window',opts.training_window,'--device',opts.device]
        for key in ('localization_config','localization_output','epochs','batch_size','learning_rate','max_episodes_per_split','loader_workers'):
            value=getattr(opts,key)
            if value is not None:arguments+=['--'+key.replace('_','-'),str(value)]
        return arguments
    def learning_stage():
        output=opts.learning_output or str(Path(opts.world_output or str(PROJECT/'results/joint_processing/world_model'))/'learning')
        oof=opts.fusion_oof_root or str(Path(output)/'oof_localization')
        common=['--localization-root',opts.localization_output or str(PROJECT/'results/joint_processing/localization'),
            '--query-root',inputs.output,'--visual-root',inputs.visual_root,'--data-root',inputs.protocol_data_root,
            '--splits',inputs.protocol_splits,'--variant',opts.world_model_variant,'--oof-root',oof,'--device',opts.device]
        preparation=[*common,'--shared-root',inputs.shared_output,'--folds',str(opts.fusion_oof_folds)]
        if opts.fusion_oof_epochs is not None:preparation+=['--epochs',str(opts.fusion_oof_epochs)]
        if opts.loader_workers is not None:preparation+=['--loader-workers',str(opts.loader_workers)]
        status=launch('multimodal_fusion.world_model.learning.oof',preparation,opts.device,[],check=True)
        if status not in (0,1) or (status and inputs.check_only):return status
        if status:
            status=launch('multimodal_fusion.world_model.learning.oof',preparation,opts.device,resources)
            if status:return status
        arguments=[*common,'--learning-output',output]
        for key in ('learning_config','dynamics_epochs','dynamics_batch_size','dynamics_learning_rate','dynamics_loader_workers'):
            value=getattr(opts,key)
            if value is not None:arguments+=['--'+key.replace('_','-'),str(value)]
        status=launch('multimodal_fusion.world_model.learning.run',arguments,opts.device,[],check=True)
        if status not in (0,1) or not status or inputs.check_only:return status
        return launch('multimodal_fusion.world_model.learning.run',arguments,opts.device,resources)
    def world_stage():
        arguments=['--localization-root',opts.localization_output or str(PROJECT/'results/joint_processing/localization'),
            '--query-root',inputs.output,'--visual-root',inputs.visual_root,'--data-root',inputs.protocol_data_root,
            '--splits',inputs.protocol_splits,'--variant',opts.world_model_variant]
        for key in ('world_config','world_output'):
            value=getattr(opts,key)
            if value is not None:arguments+=['--'+key.replace('_','-'),str(value)]
        status=launch('multimodal_fusion.world_model.run',arguments,'cpu',[],check=True)
        if status not in (0,1) or (status and inputs.check_only):return status
        if status:
            status=launch('multimodal_fusion.world_model.run',arguments,'cpu',[])
            if status:return status
        return 0 if opts.g1_only else learning_stage()
    if opts.resource_plan:
        module='multimodal_fusion.world_model.learning.run' if opts.dynamics_only else 'multimodal_fusion.localization.run'
        return launch(module,['--device',opts.device],opts.device,[*resources,'--resource-plan'])
    if has_frozen_localization(localization_root):
        status=recover_frozen_inputs(frozen_arguments,check=inputs.check_only)
        if status:return status
        if not opts.dynamics_only and not opts.world_model_only:
            status=launch('multimodal_fusion.localization.run',localization_arguments(),opts.device,[],check=True)
            if status not in (0,1):return status
            if not status:
                print('[workflow] 已完成的联合定位与输入已校验；跳过上游准备和原模型训练。',flush=True)
                return 0 if opts.train_only or opts.no_world_model else world_stage()
    if opts.dynamics_only:return learning_stage()
    if opts.world_model_only:return world_stage()
    if not opts.train_only:
        sigma_args=['--visual-root',inputs.visual_root,'--splits',inputs.protocol_splits,'--sigma-output',opts.sigma_output,
            '--oof-epochs',str(opts.oof_epochs),'--oof-folds',str(opts.oof_folds),'--device',opts.device]
        status=launch('multimodal_fusion.protocol.prepare_sigma',sigma_args,opts.device,[],check=True)
        if status not in (0,1):return status
        if status and inputs.check_only:return status
        if status:
            status=launch('multimodal_fusion.protocol.prepare_sigma',sigma_args,opts.device,resources)
            if status:return status
        status=evidence_main([*queries,'--sigma-calibration-file',str(Path(opts.sigma_output)/'sigma_calibration.json')])
        if status:return status
    if has_frozen_localization(localization_root):
        status=recover_frozen_inputs(frozen_arguments,check=inputs.check_only)
        if status:return status
    train_args=localization_arguments()
    status=launch('multimodal_fusion.localization.run',train_args,opts.device,[],check=True)
    if status not in (0,1):return status
    if status and inputs.check_only:return status
    if status:
        status=launch('multimodal_fusion.localization.run',train_args,opts.device,resources)
        if status:return status
    if opts.train_only or opts.no_world_model:return 0
    return world_stage()


if __name__=='__main__':
    try:raise SystemExit(main())
    except (OSError,ValueError,KeyError) as error:
        print('[workflow] '+str(error),file=sys.stderr,flush=True);raise SystemExit(2)

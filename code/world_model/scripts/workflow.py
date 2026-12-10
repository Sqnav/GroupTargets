"""Raw observations/group state -> auxiliary fusion OOF -> G2; no observation filter."""
import argparse
import sys
from pathlib import Path
import subprocess

PROJECT=Path(__file__).resolve().parents[3]


def launch(module,args,device,resource_args,check=False):
    command=[sys.executable,'-B','-u','-m',module,*args]
    if check:return subprocess.call(command+['--check-only'])
    return subprocess.call([sys.executable,'-B',str(PROJECT/'code/runtime_resources.py'),
        '--kind','cpu' if device=='cpu' else 'training','--',*command,*resource_args])


def run_stages(opts,inputs,resources,launch=launch,*,dynamics_only=False):
    def learning_stage():
        output=opts.learning_output or str(Path(opts.world_output or str(PROJECT/'results/joint_processing/world_model'))/'learning')
        oof=opts.fusion_oof_root or str(Path(output)/'oof_localization')
        common=['--localization-root',opts.localization_output or str(PROJECT/'results/joint_processing/localization'),
            '--query-root',inputs.output,'--visual-root',inputs.visual_root,'--data-root',inputs.protocol_data_root,
            '--splits',inputs.protocol_splits,'--variant',opts.world_model_variant,'--oof-root',oof,'--device',opts.device]
        preparation=[*common,'--shared-root',inputs.shared_output,'--folds',str(opts.fusion_oof_folds)]
        if opts.fusion_oof_epochs is not None:preparation+=['--epochs',str(opts.fusion_oof_epochs)]
        if opts.loader_workers is not None:preparation+=['--loader-workers',str(opts.loader_workers)]
        status=launch('world_model.scripts.prepare_oof',preparation,opts.device,[],check=True)
        if status not in (0,1) or (status and inputs.check_only):return status
        if status:
            status=launch('world_model.scripts.prepare_oof',preparation,opts.device,resources)
            if status:return status
        arguments=[*common,'--learning-output',output]
        for key in ('learning_config','dynamics_epochs','dynamics_batch_size','dynamics_learning_rate','dynamics_loader_workers'):
            value=getattr(opts,key)
            if value is not None:arguments+=['--'+key.replace('_','-'),str(value)]
        status=launch('world_model.scripts.train_dynamics',arguments,opts.device,[],check=True)
        if status not in (0,1) or not status or inputs.check_only:return status
        return launch('world_model.scripts.train_dynamics',arguments,opts.device,resources)
    def world_stage():
        arguments=['--localization-root',opts.localization_output or str(PROJECT/'results/joint_processing/localization'),
            '--query-root',inputs.output,'--visual-root',inputs.visual_root,'--data-root',inputs.protocol_data_root,
            '--splits',inputs.protocol_splits,'--variant',opts.world_model_variant]
        for key in ('world_config','world_output'):
            value=getattr(opts,key)
            if value is not None:arguments+=['--'+key.replace('_','-'),str(value)]
        status=launch('world_model.scripts.run_state',arguments,'cpu',[],check=True)
        if status not in (0,1) or (status and inputs.check_only):return status
        if status:
            status=launch('world_model.scripts.run_state',arguments,'cpu',[])
            if status:return status
        return 0 if opts.g1_only else learning_stage()
    return learning_stage() if dynamics_only or opts.dynamics_only else world_stage()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--g1-only',action='store_true',help='Only raw observations, group summaries and CV baseline forecasts')
    p.add_argument('--dynamics-only',action='store_true',help='Only prepare auxiliary OOF and train/check G2')
    p.add_argument('--check-only',action='store_true',help='Read-only validation; never train or allocate GPUs')
    p.add_argument('--resource-plan',action='store_true')
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--localization-root','--localization-output',dest='localization_output',default=str(PROJECT/'results/joint_processing/localization'))
    p.add_argument('--query-root',dest='output',default=str(PROJECT/'results/joint_processing/radar_queries'))
    p.add_argument('--shared-root',dest='shared_output',default=str(PROJECT/'results/joint_processing/shared_evidence'))
    p.add_argument('--visual-root',default=str(PROJECT/'results/uav_vision'))
    p.add_argument('--data-root',dest='protocol_data_root',default=str(PROJECT/'data'))
    p.add_argument('--splits',dest='protocol_splits',default=str(PROJECT/'code/uav_vision/configs/dataset_split.json'))
    p.add_argument('--variant','--world-model-variant',dest='world_model_variant',choices=('B1','B2'),default='B2')
    for key in ('world-config','world-output','learning-config','learning-output','fusion-oof-root'):p.add_argument('--'+key)
    p.add_argument('--fusion-oof-folds',type=int,default=5)
    for key in ('fusion-oof-epochs','loader-workers','dynamics-epochs','dynamics-batch-size','dynamics-loader-workers'):p.add_argument('--'+key,type=int)
    p.add_argument('--dynamics-learning-rate',type=float)
    for name in ('gpus','gpu-count','gpu-max-util','gpu-min-free-gib','gpu-timeout','gpu-poll-seconds'):p.add_argument('--'+name)
    args=p.parse_args(argv)
    if args.g1_only and args.dynamics_only:p.error('--g1-only and --dynamics-only are mutually exclusive')
    if args.check_only and args.resource_plan:p.error('--check-only and --resource-plan are mutually exclusive')
    resources=[]
    for key in ('gpus','gpu_count','gpu_max_util','gpu_min_free_gib','gpu_timeout','gpu_poll_seconds'):
        value=getattr(args,key)
        if value is not None:resources+=['--'+key.replace('_','-'),value]
    if args.resource_plan:
        module='world_model.scripts.run_state' if args.g1_only else 'world_model.scripts.train_dynamics'
        device='cpu' if args.g1_only else args.device
        return launch(module,[],device,[*resources,'--resource-plan'])
    if not (Path(args.localization_output)/'complete.json').is_file():
        print('[world model] 缺少冻结联合定位结果，请先运行 code/multimodal_fusion/run_queries.sh。',flush=True)
        return 1 if args.check_only else 2
    return run_stages(args,args,resources,launch)


if __name__=='__main__':
    try:raise SystemExit(main())
    except (OSError,ValueError,KeyError) as error:
        print('[world model] '+str(error),file=sys.stderr,flush=True);raise SystemExit(2)

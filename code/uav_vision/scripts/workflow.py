"""Inspect completed stages on CPU, then allocate GPUs only for missing work."""
import argparse
import fcntl
import json
from pathlib import Path
import sys

import torch
import runtime_resources
from . import train as depth
from ..layout import detection_input,result_path,organize_work_cache
from .visual_stages import detector_status,detection_status,feature_status
from .detection_presentation import refresh_cached_detection
from .member_visualization import render_members,visualization_status
from .group_visualization import render_groups,group_visualization_status
from . import frozen_inference
from .phase15 import data as phase_data
from .phase15 import pipeline as phase
from .module_outputs import DEFAULT_OUTPUT, export_modules, output_status


ROOT=Path(__file__).resolve().parents[1]


def arguments(argv=None):
    parser=argparse.ArgumentParser(description='视觉唯一入口：检测器 → RGB 检测/可视化 → 二维关联 → 单帧深度定位 → 群状态 → 四模块输出；完成阶段校验后跳过')
    parser.add_argument('--detector-config',type=Path,default=ROOT/'configs/dinov3_config.json',help='检测器缺失时使用的训练配置')
    parser.add_argument('--detector-training-only',action='store_true',help='仅检查/完成检测器权重阶段')
    parser.add_argument('--detection-only',action='store_true',help='仅完成检测与可视化，不进入深度定位')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/depth.json')
    parser.add_argument('--output',type=str,help='视觉深度训练目录，也作为 Phase 1.5 的 baseline')
    parser.add_argument('--baseline',type=str,help='--output 的别名；指定已有视觉深度模型目录')
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--batch-per-gpu',type=int)
    parser.add_argument('--detector-weights',type=str)
    parser.add_argument('--max-episodes-per-split',type=int,help='小样本训练检查，结束后不进入完整 Phase 1.5')
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--extract-only',action='store_true')
    parser.add_argument('--train-only',action='store_true',help='仅完成视觉深度训练，不进入 Phase 1.5')
    parser.add_argument('--phase15',action='store_true',help='显式开发验收模式：DEV 验收与 TRAIN OOF；默认按全部航迹进行冻结推理')
    parser.add_argument('--results-root',type=Path,default=DEFAULT_OUTPUT,help='检测、定位、关联、群状态四模块结果根目录；不改变训练断点目录')
    parser.add_argument('--detection-output',type=Path,help='检测结果与无 ID 可视化目录')
    parser.add_argument('--visualization-workers',type=int,default=16,help='CPU 图片并行数；RGB 使用线程，群状态 3D 使用独立进程')
    parser.add_argument('--dev-only',action='store_true',help='Phase 1.5 只做 DEV，不训练 TRAIN OOF')
    parser.add_argument('--oof-folds',type=int,default=5)
    parser.add_argument('--oof-epochs',type=int,default=50)
    parser.add_argument('--status',action='store_true',help='仅检查当前阶段，不训练、不申请 GPU')
    parser.add_argument('--resource-plan',action='store_true',help='仅预览下一个未完成阶段的资源选择')
    parser.add_argument('--gpus',default='auto')
    parser.add_argument('--gpu-count',default='auto')
    for key in ('gpu-max-util','gpu-min-free-gib','gpu-timeout','gpu-poll-seconds'):
        parser.add_argument('--'+key)
    args=parser.parse_args(argv)
    if args.output and args.baseline and Path(args.output).resolve()!=Path(args.baseline).resolve():
        parser.error('--output 与 --baseline 必须指向同一目录')
    if args.baseline:args.output=args.baseline
    if args.visualization_workers<1:parser.error('visualization workers must be positive')
    if args.oof_folds<2 or args.oof_epochs<1:parser.error('OOF folds >= 2 and epochs >= 1 required')
    return args


def baseline_status(config):
    output=Path(config['output'])
    run_path=output/'run_config.json'
    run=json.loads(run_path.read_text()) if run_path.is_file() else {}
    result=dict(status='needs_training',completed_epochs=0,world_size=run.get('world_size'),reason='缺少完整视觉深度训练产物')
    if not (output/'last.pt').is_file():return result
    last=torch.load(output/'last.pt',map_location='cpu',weights_only=False)
    if last.get('schema')!='visual_ray_depth_head_v1':raise ValueError('Unknown baseline checkpoint schema')
    result['completed_epochs']=int(last['epoch'])+1
    from .partitions import manifest_path,read_splits
    if manifest_path(config['data_root'],config) is not None:
        protocol=json.loads((Path(config['data_root'])/'protocol.json').read_text())
        expected=read_splits(config['data_root'],protocol,config)
        if config.get('max_episodes_per_split'):
            expected={role:names[:config['max_episodes_per_split']] for role,names in expected.items()}
        if last.get('training_splits')!=expected:
            return dict(status='needs_training',completed_epochs=0,world_size=None,reason='深度头按旧数据划分训练，需按前800/后200重新训练')
    # Explicitly changed optimization/data settings must never silently reuse an old model.
    old={k:v for k,v in last['config'].items() if k not in ('output','epochs')}
    requested={k:v for k,v in config.items() if k not in ('output','epochs')}
    for value in (old,requested):
        if 'detector_weights' in value:value['detector_weights']=str(result_path(value['detector_weights']))
    if old!=requested:raise ValueError('当前配置与已有深度断点不一致；请使用匹配的 --config 或新的 --output')
    needed=('best.pt','run_config.json','training_status.json','metrics.json','history.jsonl')
    needed+=('validation_predictions.jsonl',) if 'validation' in run.get('training_splits',{}) else ('val_predictions.jsonl','test_predictions.jsonl')
    if not all((output/name).is_file() for name in needed):return result
    status=json.loads((output/'training_status.json').read_text())
    best=torch.load(output/'best.pt',map_location='cpu',weights_only=False)
    if (last['signature']!=run['training_signature'] or best['signature']!=last['signature'] or
            best['feature_fingerprint']!=run['feature_fingerprint']):raise ValueError('Baseline checkpoint/run metadata binding differs')
    if result['completed_epochs']<config['epochs']:
        result['reason']=f'已完成 {result["completed_epochs"]} 轮，目标 {config["epochs"]} 轮'
    elif status.get('status')!='complete':result['reason']='训练尚未完成最终评估与保存'
    else:result.update(status='complete',reason='视觉深度权重与训练结果已完整')
    return result


def training_command(args,config):
    command=[sys.executable,'-B','-u','-m','uav_vision.scripts.launch',
        '--config',str(args.config),'--output',str(config['output']),'--device',args.device]
    for key in ('epochs','batch_per_gpu','detector_weights','max_episodes_per_split'):
        value=getattr(args,key)
        if value is not None:command+=['--'+key.replace('_','-'),str(value)]
    if args.extract_only:command+=['--extract-only']
    return command


def phase_command(args,config):
    command=[sys.executable,'-B','-u','-m','uav_vision.scripts.phase15.pipeline',
        '--phase15','--baseline',str(config['output']),'--device',args.device,
        '--oof-folds',str(args.oof_folds),'--oof-epochs',str(args.oof_epochs)]
    if args.dev_only:command+=['--dev-only']
    return command


def resource_args(args,world_size=None):
    count=args.gpu_count
    if world_size and args.device!='cpu':
        if count!='auto' and int(count)!=world_size:raise ValueError(f'恢复训练需要保持 {world_size} 张卡；Phase 1.5 可重新自动选卡')
        count=str(world_size)
    values=['--gpus',args.gpus,'--gpu-count',count]
    for key in ('gpu_max_util','gpu_min_free_gib','gpu_timeout','gpu_poll_seconds'):
        value=getattr(args,key)
        if value is not None:values+=['--'+key.replace('_','-'),str(value)]
    if args.resource_plan:values+=['--resource-plan']
    return values


def phase_status(args,config):
    if not (args.phase15 or args.dev_only):return frozen_inference.status(config['output'],args.results_root)
    store=phase_data.FeatureStore(config['output'])
    manifest,output=phase.execution_plan(store,Path(config['output']),args.dev_only,args.oof_folds,args.oof_epochs)
    complete=phase.verify_complete(output,manifest['run_fingerprint'])
    result=dict(status='complete' if complete else 'pending',output=str(output))
    if not complete and not output.exists() and (Path(args.results_root)/'.workflow/current/complete.json').is_file():
        result.update(rebuild_missing_source=True,reason='已完成运行的工作目录被删除；需重建验收/OOF 权重及预测，检测与主深度头继续复用')
    return result


def print_image_locations(results_root,detection_output=None):
    """Show the image locations even when every stage was reused."""
    root=Path(results_root).resolve()
    output=Path(detection_output) if detection_output else root/'detection/dinov3_rgb'
    folder=output.with_name(output.name+'_errors')
    marker=folder/'manifest.json'
    if marker.is_file():
        saved=json.loads(marker.read_text())
        print(f'[images] 检测错误图：{folder.resolve()}（{saved["frames"]} 张；误检/漏检帧）',flush=True)
    for module,label in (('localization','定位误差图'),('association','关联 ID 图')):
        folder=root/module/'visualizations'
        saved=json.loads((folder/'manifest.json').read_text())
        pictures=sorted(p for p in saved['artifacts'] if p.startswith('visualizations/') and p.endswith('.png'))
        print(f'[images] {label}：{folder}（{len(pictures)} 张）',flush=True)
        if pictures:print(f'         示例：{root/module/pictures[0]}',flush=True)
    folder=root/'association/association_errors'
    saved=json.loads((folder/'manifest.json').read_text())
    print(f'[images] 关联异常图：{folder}（{saved["error_frames"]} 张；仅异常帧）',flush=True)
    folder=root/'group_state/visualizations'
    saved=json.loads((folder/'manifest.json').read_text())
    print(f'[images] 群状态 3D + GT 图：{folder}（{saved["counts"]["frames"]} 张）',flush=True)
    pictures=sorted(p for p in saved['artifacts'] if p.endswith('.png'))
    if pictures:print(f'         示例：{folder/pictures[0]}',flush=True)
    print('[images] 全量图片按 episode_XXXXXX / frame_XXXXX.png 保存。',flush=True)


def finish_outputs(args,config,phase_output):
    export_modules(config['output'],phase_output,None,args.results_root)
    if visualization_status(phase_output,args.results_root,config)['status']!='complete':
        render_members(phase_output,args.results_root,config,args.visualization_workers)
    else:print('[workflow] 定位误差与统一 ID 关联图片已完整，跳过。',flush=True)
    if group_visualization_status(phase_output,args.results_root,config)['status']!='complete':
        render_groups(phase_output,args.results_root,config,args.visualization_workers)
    else:print('[workflow] 群状态 3D 与 GT 对比图片已完整，跳过。',flush=True)
    # Removed only after the replacement outputs and pictures have succeeded.
    import shutil
    legacy=Path(args.results_root)/'association/target_id_mapping'
    if legacy.exists():shutil.rmtree(legacy)
    print_image_locations(args.results_root,args.detection_output)
    return 0


def run_all(args,config):
    stages={}
    detector_config=json.loads(args.detector_config.read_text())
    detector=detector_status(config['detector_weights'],config,detector_config)
    trained=result_path(detector_config['output'])/'best.pt'
    if detector['status']!='complete' and trained.is_file():
        candidate=detector_status(trained,config,detector_config)
        if candidate['status']=='complete' or candidate.get('checkpoint_available'):
            detector=candidate;config['detector_weights']=str(trained);args.detector_weights=str(trained)
    stages['detector']=detector
    if detector['status']!='complete':
        if args.status:
            print(json.dumps(dict(stages=stages,next_stage='detector_training'),ensure_ascii=False,indent=2));return 0
        if args.device=='cpu' and not args.resource_plan:raise RuntimeError('检测器训练需要 CUDA；请使用默认 --device cuda')
        print('[workflow] '+detector.get('reason','检测器尚未完成')+'，先完成检测器训练。',flush=True)
        command=[sys.executable,'-B','-u','-m','uav_vision.scripts.training_launcher','--queue','--config',str(args.detector_config)]
        code=runtime_resources.run('training',command+resource_args(args,detector.get('world_size')))
        if code or args.resource_plan:return code
        detector=detector_status(trained,config,detector_config)
        if detector['status']!='complete':raise RuntimeError('检测器训练未产出有效权重，停止后续阶段')
        config['detector_weights']=str(trained);args.detector_weights=str(trained);stages['detector']=detector
    elif not args.status:print('[workflow] 检测器权重已通过校验，跳过检测器训练。',flush=True)
    if args.detector_training_only:
        if args.status:print(json.dumps(dict(stages=stages,next_stage='complete'),ensure_ascii=False,indent=2))
        return 0
    full_detection=not (args.train_only or args.extract_only or args.max_episodes_per_split is not None)
    if full_detection or args.detection_only:
        output=result_path(args.detection_output) if args.detection_output else detection_input()
        args.detection_output=output
        detection=detection_status(config,output,detector['weights_sha256'],save_checks=not (args.status or args.resource_plan));stages['detection']=detection
        if detection['status']!='complete' and not (args.status or args.resource_plan):
            if refresh_cached_detection(config,output,args.visualization_workers):
                detection=detection_status(config,output,detector['weights_sha256'],save_checks=True);stages['detection']=detection
        if detection['status']!='complete':
            if args.status:
                print(json.dumps(dict(stages=stages,next_stage='rgb_detection'),ensure_ascii=False,indent=2));return 0
            print('[workflow] '+detection['reason']+'，执行 RGB 检测/时序过滤/无 ID 可视化。',flush=True)
            command=[sys.executable,'-B','-u','-m','uav_vision.scripts.dinov3_pipeline',
                '--input',str(config['data_root']),'--output',str(output),'--weights',str(config['detector_weights']),
                '--confidence',str(config['confidence']),'--device',args.device,'--export-error-images','--temporal-filter']
            code=runtime_resources.run('detection',command+resource_args(args))
            if code or args.resource_plan:return code
            detection=detection_status(config,output,detector['weights_sha256'],save_checks=not (args.status or args.resource_plan));stages['detection']=detection
            if detection['status']!='complete':raise RuntimeError('检测阶段未完整完成，停止后续阶段：'+detection['reason'])
        elif not args.status:print('[workflow] RGB 检测、时序过滤和无 ID 可视化已完整，跳过。',flush=True)
    if args.detection_only:
        if args.status:print(json.dumps(dict(stages=stages,next_stage='complete'),ensure_ascii=False,indent=2))
        return 0
    args.checked_stages=stages
    return execute(args,config)


def execute(args,config):
    state=baseline_status(config)
    checked=getattr(args,'checked_stages',{})
    if state['status']=='complete' and not args.extract_only:
        features=feature_status(config);checked['frozen_features']=features
        if features['status']!='complete':
            if args.status:
                print(json.dumps(dict(stages=checked,baseline=state,next_stage='frozen_features'),ensure_ascii=False,indent=2));return 0
            print('[workflow] '+features['reason']+'，补齐 ROI 缓存后继续。',flush=True)
            command=training_command(args,config)+['--extract-only']
            result=runtime_resources.run('training',command+resource_args(args))
            if result or args.resource_plan:return result
            checked['frozen_features']=feature_status(config)
            if checked['frozen_features']['status']!='complete':raise RuntimeError('ROI 缓存仍不完整，停止后续阶段')
    stop_after_training=args.train_only or args.extract_only or args.max_episodes_per_split is not None
    if args.status:
        result=dict(stages=checked,baseline=state,next_stage='visual_depth')
        if state['status']=='complete':
            if stop_after_training:result['next_stage']='complete'
            else:
                key='phase15' if args.phase15 or args.dev_only else 'frozen_inference'
                result[key]=phase_status(args,config)
                result['next_stage']=key
                if result[key]['status']=='complete':
                    result['module_outputs']=output_status(config['output'],result[key]['output'],args.detection_output,args.results_root)
                    result['next_stage']='complete' if result['module_outputs']['status']=='complete' else 'module_outputs'
                    if result['module_outputs']['status']=='complete':
                        result['visualizations']=visualization_status(result[key]['output'],args.results_root,config)
                        if result['visualizations']['status']!='complete':result['next_stage']='member_visualizations'
                        else:
                            result['group_visualizations']=group_visualization_status(result[key]['output'],args.results_root,config)
                            if result['group_visualizations']['status']!='complete':result['next_stage']='group_visualizations'
        print(json.dumps(result,ensure_ascii=False,indent=2));return 0
    if args.extract_only or state['status']!='complete':
        print('[workflow] '+('仅提取冻结视觉特征。' if args.extract_only else state['reason']+'，自动开始/恢复视觉深度训练。'),flush=True)
        result=runtime_resources.run('training',training_command(args,config)+resource_args(args,state.get('world_size')))
        if result or args.resource_plan:return result
        if args.extract_only:return 0
        state=baseline_status(config)
        if state['status']!='complete':raise RuntimeError('视觉深度阶段尚未完整完成，未进入 Phase 1.5')
    else:print('[workflow] 已有完整视觉深度权重，跳过原模型训练。',flush=True)
    if stop_after_training:
        print('[workflow] 指定为训练/小样本模式，本次在视觉深度阶段结束。',flush=True);return 0
    if not (args.phase15 or args.dev_only):
        if args.resource_plan:
            print('[workflow] 下一阶段使用 CPU 对全部航迹做二维关联、单帧定位及逐帧可视化，无需 GPU。',flush=True)
            return 0
        output=frozen_inference.run(config['output'],args.results_root,args.visualization_workers)
        return finish_outputs(args,config,output)
    phase_state=phase_status(args,config)
    if phase_state['status']=='complete':
        print('[workflow] Phase 1.5 已完整，产物 SHA 校验通过；无需申请 GPU。\n'+phase_state['output'],flush=True)
        if not args.resource_plan:return finish_outputs(args,config,phase_state['output'])
        print('[workflow] 后续仅需 CPU 校验/导出四模块结果，无需 GPU。',flush=True)
        return 0
    if phase_state.get('rebuild_missing_source'):print('[workflow] '+phase_state['reason'],flush=True)
    print('[workflow] 自动进入视觉验收与群状态准备：'+('DEV 验收与导出。' if args.dev_only else 'DEV 验收、TRAIN OOF、群状态与关系图导出。'),flush=True)
    result=runtime_resources.run('training',phase_command(args,config)+resource_args(args))
    if not result and not args.resource_plan:return finish_outputs(args,config,phase_state['output'])
    return result


def main(argv=None):
    args=arguments(argv);config=depth.configuration(args)
    if args.status or args.resource_plan:return run_all(args,config)
    output=Path(config['output']);output.mkdir(parents=True,exist_ok=True)
    with (output/'.workflow.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('该目录的自动工作流已运行，请等待完成')
        organize_work_cache()
        return run_all(args,config)


if __name__=='__main__':raise SystemExit(main())

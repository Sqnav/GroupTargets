"""G1: raw frozen fusion observations, group summaries and an explicit CV baseline."""
import argparse
from contextlib import contextmanager
import copy
import fcntl
import json
import os
from pathlib import Path
import sys

import numpy as np
from tqdm import tqdm

from multimodal_fusion.scripts.common import atomic_json, clean, digest, sha_file
from multimodal_fusion.scripts.query_radar import PROJECT
MODULE = Path(__file__).resolve().parents[1]
from ..src.data import load_sources
from ..src.evaluation import OfflineEvaluator
from ..src.tracker import HierarchicalTracker, SOURCE_MODE
from world_model.scripts.source_compatibility import core_files, source_key, source_sha

SCHEMA = 'hierarchical_group_member_world_model_raw_observations_v2'


def implementation_sha():
    return digest({source_key(p): source_sha(p) for p in core_files()})


def load_config(path):
    config = json.loads(Path(path).read_text())
    for name in ('history_frames', 'occlusion_frames'):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError('Expected positive integer ' + name)
    for name in ('visualization_episodes', 'visualization_origins_per_episode', 'occlusion_episodes'):
        if type(config[name]) is not int or config[name] < 0:
            raise ValueError('Expected nonnegative integer ' + name)
    if config['history_frames'] < 2:
        raise ValueError('At least two historical frames are needed for physical velocity')
    if config['forecast_horizons'] != [5, 10]:
        raise ValueError('G1 acceptance horizons are fixed at 5 and 10 future frames')
    if config['evaluation_split'] != 'validation':
        raise ValueError('Held-out evaluation uses validation; no TEST dataset is added')
    if not np.isfinite(config['transverse_std_m']) or config['transverse_std_m'] <= 0:
        raise ValueError('transverse_std_m must be positive')
    HierarchicalTracker(config['tracker'])  # validate before creating any output
    return config


@contextmanager
def atomic_jsonl(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        with temporary.open('w') as stream:
            yield lambda value: stream.write(json.dumps(clean(value), ensure_ascii=False, allow_nan=False) + '\n')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def complete(path, binding):
    try:
        record = json.loads((Path(path) / 'complete.json').read_text())
        files = record['artifacts_sha256']
        return (record.get('status') == 'complete' and record.get('binding') == clean(binding)
                and bool(files) and all(sha_file(Path(path) / name) == sha for name, sha in files.items()))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def evenly_spaced(items, count):
    if not items or count <= 0:
        return []
    return [items[i] for i in np.unique(np.linspace(0, len(items) - 1, min(count, len(items))).round().astype(int))]


def future_schedule(frames, index, count):
    """Only timestamps are queried; future observations never enter the tracker."""
    now = frames[index]
    dt = float(now['physical_time_s'] - frames[index - 1]['physical_time_s'])
    schedule = [(r['frame_idx'], float(r['physical_time_s'])) for r in frames[index + 1:index + 1 + count]]
    last_frame, last_time = schedule[-1] if schedule else (now['frame_idx'], now['physical_time_s'])
    while len(schedule) < count:
        last_frame += 1
        last_time += dt
        schedule.append((last_frame, last_time))
    return schedule


def compact_forecast(state):
    """Avoid repeating LOMO matrices and source descriptions at every future step."""
    keys = ('world_track_id', 'source_track_uid', 'source_track_id', 'position_3d', 'velocity',
            'position_covariance', 'velocity_valid', 'reliability', 'relative_position', 'relative_velocity',
            'valid', 'observed', 'forecast_only', 'source')
    return {**{k: state.get(k) for k in ('episode_id', 'frame_idx', 'physical_time_s', 'coordinate_frame', 'group',
                                       'source_mode', 'forecast_only', 'source')},
            'members': [{k: m.get(k) for k in keys} for m in state['members']]}


def occlusion_case(frames, config):
    """Controlled sensor dropout, selected without GT or future observations."""
    start = config['history_frames']
    stop = start + config['occlusion_frames']
    if len(frames) <= stop or not frames[start - 1]['members']:
        return dict(status='ineligible', reason='insufficient history, members, or reappearance frames'), []
    valid = [m for m in frames[start - 1]['members'] if m['localization_valid']]
    if not valid:
        return dict(status='ineligible', reason='no valid member at dropout origin'), []
    uid = sorted(valid, key=lambda m: m['track_uid'])[0]['track_uid']
    tracker = HierarchicalTracker(config['tracker'])
    states = []
    expected_id = None
    retained = []
    suppressed = 0
    recovery = None
    for i, original in enumerate(frames):
        frame = copy.deepcopy(original)
        if start <= i < stop:
            suppressed += sum(m['track_uid'] == uid and m['localization_valid'] for m in frame['members'])
            frame['members'] = [m for m in frame['members'] if m['track_uid'] != uid]
        state = tracker.step(frame)
        states.append(state)
        current = [m for m in state['members'] if m['source_track_uid'] == uid]
        if i == start - 1 and current:
            expected_id = current[0]['world_track_id']
        if start <= i < stop:
            retained.append(any(m['world_track_id'] == expected_id for m in state['members']))
        if i >= stop and recovery is None and any(m['track_uid'] == uid and m['localization_valid'] for m in original['members']):
            observed = [m for m in current if m['observed']]
            recovery = dict(frame_idx=frame['frame_idx'], physical_time_s=frame['physical_time_s'],
                            observed=bool(observed), world_track_id=observed[0]['world_track_id'] if observed else None,
                            same_world_id=bool(observed and observed[0]['world_track_id'] == expected_id))
    return dict(status='complete', source_track_uid=uid, original_world_track_id=expected_id,
                start_frame_idx=frames[start]['frame_idx'], hidden_frame_count=stop-start,
                suppressed_observations=suppressed, retained_each_hidden_frame=retained,
                recovered=recovery, uses_GT=False, scenario='synthetic observation dropout; not natural occlusion frequency'), states


def process_episode(name, frames, folder, config, binding, evaluator=None, make_occlusion=False):
    folder = Path(folder)
    episode_binding = {**binding, 'episode_id': name, 'occlusion_enabled': make_occlusion}
    if complete(folder, episode_binding):
        return json.loads((folder / 'evaluation.json').read_text()), True
    tracker = HierarchicalTracker(config['tracker'])
    records = []
    eligibility = {str(h): dict(eligible_origins=0, insufficient_future=0) for h in config['forecast_horizons']}
    with atomic_jsonl(folder / 'states.jsonl') as write_state, atomic_jsonl(folder / 'forecasts.jsonl') as write_forecast:
        for i, frame in enumerate(frames):
            state = tracker.step(frame)
            state['split'] = frame.get('split')
            write_state(state)
            if i + 1 < config['history_frames']:
                continue
            schedule = future_schedule(frames, i, max(config['forecast_horizons']))
            predictions = tracker.forecast([t for _, t in schedule])
            for prediction, (fid, time) in zip(predictions, schedule):
                prediction['frame_idx'] = fid
                prediction['physical_time_s'] = time
            write_forecast(dict(episode_id=name, origin_frame_idx=frame['frame_idx'],
                                origin_time_s=frame['physical_time_s'], coordinate_frame='base_local',
                                history_frames_seen=i+1, horizons=config['forecast_horizons'],
                                source_mode=SOURCE_MODE, source='raw_cv_baseline', forecast_only=True,
                                uses_future_observations=False, future_times_are_query_schedule=True,
                                predictions=[compact_forecast(s) for s in predictions]))
            for horizon in config['forecast_horizons']:
                if len(frames) - i - 1 < horizon:
                    eligibility[str(horizon)]['insufficient_future'] += 1
                    continue
                eligibility[str(horizon)]['eligible_origins'] += 1
                if evaluator is not None:
                    record = evaluator.evaluate_forecast(frame, state, predictions[:horizon], horizon)
                    if record is not None:
                        records.append(record)
    result = dict(episode_id=name, frame_count=len(frames), insufficient_history_frames=min(len(frames), config['history_frames']-1),
                  eligibility=eligibility, records=records, occlusion=None)
    paths = ['states.jsonl', 'forecasts.jsonl', 'evaluation.json']
    if make_occlusion:
        result['occlusion'], states = occlusion_case(frames, config)
        with atomic_jsonl(folder / 'occlusion_states.jsonl') as write:
            for state in states:
                write(state)
        paths.append('occlusion_states.jsonl')
    atomic_json(folder / 'evaluation.json', result)
    atomic_json(folder / 'complete.json', dict(status='complete', binding=episode_binding,
                artifacts_sha256={p: sha_file(folder / p) for p in paths}))
    return result, False


def write_report(output, config, metrics, source_binding, occlusion):
    lines = ['# 群体—成员分层世界模型：G1', '',
        '本报告覆盖 G1 原始观测组织、群状态统计和原始匀速预测基线；G2 学习型预测及训练结果见 learning/。没有新增 TEST 数据集。',
        '输入为冻结 Phase F 的联合定位位置、预测深度标准差、视觉射线和身份。没有重新查询四维雷达。',
        '当前位置和定位协方差直接保留融合定位输出，不执行 IMM、Kalman、平滑或运动门控二次关联。',
        '群体用鲁棒聚合得到中心、运动和空间形状；成员相对位置和速度允许变化，不施加刚性编队约束。',
        '当前群状态和 LOMO 只聚合当前有效观测；LOMO 排除本成员。没有用群中心或同伴运动补造缺失观测。群中心协方差保留共同相机误差下限。',
        '融合 σ 及横向噪声尚未校准，因此协方差是工作模型；经验覆盖率不能等同于已校准证明。可靠性分数也不是校准的存在概率。',
        '严格复用上游 Track UID 对齐历史；world_track_id 是 episode 内该身份的稳定编号，不会按位置把两个源身份合并。',
        '速度由最近两次真实观测差分，加速度由相邻速度区间的中点时间差计算；历史不足或间隔过大时标为无效。时间差读取 physical_time_s。',
        '缺失成员仅保留身份和最后真实观测记录；当前 position_3d=null、valid=false、observed=false。缺失标记不会被预测位置替代。',
        'forecasts.jsonl 单独保存 raw_cv_baseline：从最后真实观测按历史速度外推，速度无效时保持最后位置；标记 forecast_only=true，不写回当前观测。',
        f'预热 {config["history_frames"]} 帧后导出未来 5 / 10 帧。在线丢失超过配置期限才退役；开放预测期间不因预测时长而删除成员。',
        'Validation 完整可用的未来区间用于计分。短 episode 的不足历史/未来窗口单列，绝不补 GT 或截短后冒充 10 帧评价。',
        '本报告的 TRAIN 保存运行状态但不报告为泛化性能。G2 另用 episode 级辅助融合头条件 OOF，不把这里的主模型训练内预测作为 G2 训练输入；视觉前端仍冻结，未实现完整视觉链 OOF。',
        '未来 GT 仅由离线评价/可视化读取，起点匹配固定后不在未来重新配对以降低误差。',
        'G1 本身不拟合神经参数；G2 另行训练群体/成员动态残差与空间形状。当前不建模群体分裂合并。', '',
        '## 验证结果', '', '```json', json.dumps(clean(metrics), ensure_ascii=False, indent=2), '```', '',
        '## 人工连续遮挡与重现', '', '只对少量等间隔选取的 Validation 航迹施加缺失观测；不是自然遮挡发生率。', '',
        '```json', json.dumps(clean(occlusion), ensure_ascii=False, indent=2), '```', '',
        '输入绑定 SHA：`' + digest(source_binding) + '`。代码 SHA：`' + implementation_sha() + '`。', '']
    (Path(output) / 'WORLD_MODEL_REPORT_CN.md').write_text('\n'.join(lines))


def run(args):
    config = load_config(args.world_config)
    output = Path(args.world_output).resolve()
    for value in (args.localization_root, args.query_root, args.visual_root, args.data_root):
        path = Path(value).resolve()
        if output.is_relative_to(path) or path.is_relative_to(output):
            raise ValueError('World-model output must be separate from input folders')
    if not (Path(args.localization_root) / 'complete.json').is_file():
        print('[world model] Phase F 尚无完整冻结预测；先完成联合定位。', flush=True)
        return 1 if args.check_only else 2
    sources = load_sources(args.localization_root, args.query_root, args.splits, args.variant,
                           transverse_std_m=config['transverse_std_m'])
    evaluator = OfflineEvaluator(args.data_root, args.visual_root, args.splits)
    source_binding = {k: v for k, v in sources.binding.items() if k != 'sources'}
    evaluation_binding = {k: v for k, v in evaluator.binding.items() if k != 'sources'}
    binding = dict(schema=SCHEMA, source_mode=SOURCE_MODE, filtering_enabled=False,
                   baseline='raw_cv_baseline', source=source_binding, config=config,
                   implementation_sha256=implementation_sha(),
                   evaluation=evaluation_binding, TEST_added=False, neural_training=False)
    if complete(output, binding):
        print('[world model] G1 状态、预测和评价校验通过，跳过。', flush=True)
        return 0
    if args.check_only:
        print('[world model] G1 产物缺失或输入已更新。', flush=True)
        return 1
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.world_model.lock').open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('G1 输出正被另一个进程使用，请等待该进程完成') from None
        validation = [n for n in sources.episodes if sources.split_of[n] == 'validation']
        occlusion_names = set(evenly_spaced(validation, config['occlusion_episodes']))
        plot_names = set(evenly_spaced(validation, config['visualization_episodes']))
        occlusion = []
        counts = dict(episodes=0, frames=0, reused_episodes=0)
        receipts = []
        eligibility = {str(h): dict(eligible_origins=0, insufficient_future=0) for h in config['forecast_horizons']}
        # Offline evaluator's accumulation is reset because resumed episodes contribute saved rows.
        all_records = []
        with tqdm(sources.episodes, desc='Raw observations + group state', unit='episode', dynamic_ncols=True) as progress:
            for name in progress:
                frames = list(sources.iter_episode_frames(name))
                for frame in frames:
                    frame['split'] = sources.split_of[name]
                folder = output / 'predictions' / name
                result, reused = process_episode(name, frames, folder, config, binding,
                    evaluator if name in validation else None, name in occlusion_names)
                all_records.extend(result['records'])
                counts['episodes'] += 1
                counts['frames'] += result['frame_count']
                counts['reused_episodes'] += int(reused)
                if name in validation:
                    for horizon, values in result['eligibility'].items():
                        for key, value in values.items():
                            eligibility[horizon][key] += value
                if result['occlusion'] is not None:
                    occlusion.append(dict(episode_id=name, **result['occlusion']))
                receipts.append(f'predictions/{name}/complete.json')
                progress.set_postfix(frames=counts['frames'], reused=counts['reused_episodes'])
        evaluator.records = all_records
        metrics = evaluator.summary()
        atomic_json(output / 'metrics.json', dict(validation=metrics, forecast_eligibility=eligibility,
                    source_mode=SOURCE_MODE, baseline='raw_cv_baseline', filtering_enabled=False,
                    scope='validation episodes only; TRAIN is operational state export', counts=counts))
        atomic_json(output / 'occlusion_metrics.json', occlusion)
        from ..src.plotting import render_samples
        images = render_samples(output, plot_names, config['visualization_origins_per_episode'], evaluator)
        atomic_json(output / 'run_config.json', binding)
        write_report(output, config, metrics, sources.binding, occlusion)
        if implementation_sha() != binding['implementation_sha256']:
            raise ValueError('G1 source changed while running; rerun for a consistent result')
        sources.validate_unchanged()
        evaluator.validate_unchanged()
        paths = receipts + images + ['metrics.json', 'occlusion_metrics.json', 'run_config.json', 'WORLD_MODEL_REPORT_CN.md']
        # Bind individual episode outputs as well as markers so deleted frames cannot pass a restart check.
        for name in sources.episodes:
            prefix = f'predictions/{name}'
            marker = json.loads((output / prefix / 'complete.json').read_text())
            paths.extend(f'{prefix}/{p}' for p in marker['artifacts_sha256'])
        atomic_json(output / 'complete.json', dict(status='complete', binding=binding,
                    artifacts_sha256={p: sha_file(output / p) for p in paths}))
    print('[world model] G1 完成：' + str(output / 'WORLD_MODEL_REPORT_CN.md'), flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--localization-root', default=str(PROJECT / 'results/joint_processing/localization'))
    parser.add_argument('--query-root', default=str(PROJECT / 'results/joint_processing/radar_queries'))
    parser.add_argument('--visual-root', default=str(PROJECT / 'results/uav_vision'))
    parser.add_argument('--data-root', default=str(PROJECT / 'data'))
    parser.add_argument('--splits', default=str(PROJECT / 'code/uav_vision/configs/dataset_split.json'))
    parser.add_argument('--world-config', default=str(MODULE / 'configs/world_model.json'))
    parser.add_argument('--world-output', default=str(PROJECT / 'results/joint_processing/world_model'))
    parser.add_argument('--variant', choices=('B1', 'B2'), default='B2')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print('[world model] Error: ' + str(error), file=sys.stderr, flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

"""Bounded, reproducible scenario redraws before any plan has been published.

Search failures are retained, never converted to passing data. A journal commit
selects the next draw atomically; interrupted callers reuse that same draw.
"""
import copy
import hashlib
import json
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def policy(args,dataset_config=None):
    result=dict(geometry_attempts=getattr(args,'scenario_geometry_attempts',10000),
                route_candidates=getattr(args,'scenario_route_candidates',8),
                max_resamples=getattr(args,'max_scenario_resamples',-1))
    if any(type(v) is not int or v < (-1 if k=='max_resamples' else 1) for k,v in result.items()):
        raise ValueError('Invalid bounded scenario search policy')
    if coverage_policy(dataset_config) is not None:
        # A fixed class/asset slot must not retry an impossible cell forever.
        limit=int(dataset_config['sampling_coverage']['max_scene_draws'])-1
        result['max_resamples']=limit if result['max_resamples']<0 else min(limit,result['max_resamples'])
    return result


def coverage_policy(dataset_config):
    if not isinstance(dataset_config,dict):return None
    value=dataset_config.get('sampling_coverage')
    if value is None:return None
    if (dataset_config.get('motion_policy_version') not in ('clear_approach_v4','expert_follow_v1') or
            not isinstance(value,dict) or value.get('version') not in ('balanced_scene_cells_v1','balanced_fixed_formation_cells_v2') or
            type(value.get('max_scene_draws')) is not int or not 1<=value['max_scene_draws']<=1000):
        raise ValueError('Invalid bounded balanced-scene coverage policy')
    from formation_counts import FIXED_COUNT_POLICY,formation_member_choices
    fixed=dataset_config.get('group_size_policy')==FIXED_COUNT_POLICY
    if fixed!=(value['version']=='balanced_fixed_formation_cells_v2'):
        raise ValueError('Coverage version differs from the formation cardinality policy')
    if fixed:
        choices=formation_member_choices(dataset_config)
        if value.get('member_counts')!=sorted({v[0] for v in choices.values()}):
            raise ValueError('Coverage member counts differ from the fixed formation counts')
    return copy.deepcopy(value)


def assignment_for_episode(episode,start,count,origin_seed,dataset_config):
    """Reproducible marginal quotas; assignment never follows easy successes."""
    coverage=coverage_policy(dataset_config)
    if coverage is None:return None
    from formation_counts import formation_member_choices,FIXED_COUNT_POLICY
    choices=formation_member_choices(dataset_config);structures=tuple(choices)
    from uav_assets import ASSET_IDS
    number=int(episode.rsplit('_',1)[-1]);slot=number-int(start)
    if type(count) is not int or count<1 or not 0<=slot<count:
        raise ValueError('Episode lies outside the frozen coverage batch')
    if type(origin_seed) is not int:raise ValueError('A coverage slot needs its original integer seed')
    kind=structures[slot%len(structures)]
    members=(choices[kind][0] if dataset_config.get('group_size_policy')==FIXED_COUNT_POLICY else
             5+(slot//len(structures)+slot//(20*len(structures)))%6)
    return dict(version=coverage['version'],slot_index=slot,batch_start=int(start),batch_count=count,
        formation_type=kind,
        asset_id=ASSET_IDS[(slot//len(structures)+7*(slot%len(structures)))%len(ASSET_IDS)],
        member_count=members,
        range_bin=slot%3,view_bin=(slot//3)%3,off_axis_bin=(slot//9)%3,
        scene_family_id='scene_'+hashlib.sha256(('rvwm_scene_family_v1:'+str(origin_seed)).encode()).hexdigest()[:24])


def assigned_configuration(config,assignment):
    result=copy.deepcopy(config)
    if assignment is not None:result['sampling_assignment']=copy.deepcopy(assignment)
    return result


def coverage_summary(episodes,start,count,dataset_config):
    if coverage_policy(dataset_config) is None:return None
    from collections import Counter
    fields=('formation_type','asset_id','member_count','range_bin','view_bin','off_axis_bin')
    target={key:Counter() for key in fields};planned={key:Counter() for key in fields};complete={key:Counter() for key in fields}
    unfilled=[];failed=[]
    for number in range(start,start+count):
        name=f'episode_{number:06d}'
        assignment=assignment_for_episode(name,start,count,0,dataset_config)
        for key in fields:target[key][str(assignment[key])]+=1
        row=episodes.get(name,{})
        actual=row.get('sampling_assignment')
        if actual is not None and any(actual.get(key)!=assignment[key] for key in fields):
            raise ValueError('Published coverage cell differs from frozen slot: '+name)
        planned_ok=row.get('phases',{}).get('plan',{}).get('status')=='passed'
        complete_ok=row.get('status')=='complete'
        if (planned_ok or complete_ok) and actual is not None:
            for key in fields:
                if planned_ok:planned[key][str(actual[key])]+=1
                if complete_ok:complete[key][str(actual[key])]+=1
        if not complete_ok or actual is None:unfilled.append(name)
        if row.get('coverage_status')=='unfilled_after_bounded_search':failed.append(name)
    return dict(version=coverage_policy(dataset_config)['version'],target={k:dict(v) for k,v in target.items()},
        planned={k:dict(v) for k,v in planned.items()},completed={k:dict(v) for k,v in complete.items()},
        unfilled_episodes=unfilled,bounded_search_exhausted_episodes=failed,
        quotas_satisfied=not unfilled,interpretation='Counts refer to accepted slots, not just uniform proposals; failed cells remain unfilled')


def draw_seed(episode,origin_seed,generation):
    return int.from_bytes(hashlib.sha256(f'planning_resampling_v1:{episode}:{origin_seed}:{generation}'.encode()).digest()[:8],'little')%(2**63-1)


def load(folder,episode,original=None):
    path=Path(folder)/'planning_resampling.json'
    if path.is_symlink():raise ValueError('Scenario journal cannot be a symlink')
    if not path.exists():return None
    value=json.loads(path.read_text());payload={k:v for k,v in value.items() if k!='sha256'}
    if value.get('sha256')!=digest(payload) or value.get('version')!=1 or value.get('episode')!=episode:
        raise ValueError('Invalid scenario resampling journal: '+episode)
    draws=value.get('draws',[])
    limit=value['policy']['max_resamples']
    if type(limit) is not int or limit < -1 or not draws or (limit>=0 and len(draws)>limit+1):
        raise ValueError('Scenario resampling count exceeds its committed limit')
    first=draws[0]['scenario']
    if original is not None and first!=original:raise ValueError('Original scenario changed: '+episode)
    for i,row in enumerate(draws):
        scenario=row['scenario']
        if (row.get('generation')!=i or scenario.get('episode')!=episode
                or set(scenario)!={'episode','seed','scenario_spec'} or type(scenario['seed']) is not int
                or not isinstance(scenario['scenario_spec'],dict) or not scenario['scenario_spec']):
            raise ValueError('Invalid scenario draw: '+episode)
        if i and scenario['seed']!=draw_seed(episode,first['seed'],i):
            raise ValueError('Scenario redraw seed changed: '+episode)
        if scenario['scenario_spec'].get('sampling_assignment')!=first['scenario_spec'].get('sampling_assignment'):
            raise ValueError('Coverage assignment changed while redrawing: '+episode)
    return value


def commit(folder,value):
    from generate_echoes import atomic_text
    path=Path(folder)/'planning_resampling.json'
    if path.is_symlink():raise ValueError('Scenario journal cannot be a symlink')
    value=copy.deepcopy(value);value.pop('sha256',None);value['sha256']=digest(value)
    atomic_text(path,json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    return value


def initialize(folder,episode,original,settings):
    value=load(folder,episode,original)
    if value is not None:
        if value['policy']!=settings:raise ValueError('Resume with the committed scenario search budgets: '+episode)
        return value
    return commit(folder,dict(version=1,episode=episode,policy=settings,
        draws=[dict(generation=0,scenario=copy.deepcopy(original),trigger=None)],
        interpretation='Budget-conditioned resampling; accepted scenarios are not an unbiased uniform sample'))


def active_folder(base,journal):
    generation=journal['draws'][-1]['generation'] if journal else 0
    return Path(base)/f'resample_{generation:03d}' if generation else Path(base)


def extend_until_success(folder,journal,settings,*,exhausted_report=None,dataset_config=None):
    """Lift only the lifetime draw cap; preserve per-scenario work limits.

    An authenticated terminal report can replace an already-exhausted last draw
    immediately. Policy transition and the fresh draw commit together, so a
    restart neither repeats the failed draw nor redraws twice.
    """
    if journal['policy']==settings:return journal
    if journal['draws'][0]['scenario']['scenario_spec'].get('sampling_assignment') is not None:
        raise ValueError('Balanced coverage slots retain their bounded draw cap; unfilled cells require an explicit new batch')
    if (settings.get('max_resamples')!=-1 or journal['policy']['max_resamples']<0
            or any(settings.get(k)!=v for k,v in journal['policy'].items() if k!='max_resamples')):
        raise ValueError('Only the lifetime redraw cap may be lifted; preserve scenario work budgets')
    updated=copy.deepcopy(journal)
    updated.setdefault('policy_transitions',[]).append(dict(
        previous_journal_sha256=journal['sha256'],previous_policy=copy.deepcopy(journal['policy']),
        new_policy=copy.deepcopy(settings),reason='Require a successful episode; bounded attempts with fair requeue'))
    updated['policy']=copy.deepcopy(settings)
    if exhausted_report is not None:
        path=Path(exhausted_report);raw=path.read_bytes();report=json.loads(raw)
        current=journal['draws'][-1]['scenario']
        if (report.get('status') not in ('budget_exhausted','geometry_exhausted')
                or report.get('episode')!=journal['episode'] or report.get('seed')!=current['seed']
                or report.get('scenario_spec')!=current['scenario_spec']):
            raise ValueError('Previous terminal report does not certify this exhausted scenario')
        trigger=dict(reason=report['status'],report=str(path),
            report_identity=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),
            lifetime_cap_removed=True)
        return redraw(folder,updated,trigger,dataset_config)
    return commit(folder,updated)


def redraw(folder,journal,trigger,dataset_config=None):
    """Caller must establish structured exhaustion and absence of outputs."""
    import numpy as np
    from group_planner import sample_spec
    generation=len(journal['draws'])
    limit=journal['policy']['max_resamples']
    if limit>=0 and generation>limit:return None
    seed=draw_seed(journal['episode'],journal['draws'][0]['scenario']['seed'],generation)
    assignment=journal['draws'][0]['scenario']['scenario_spec'].get('sampling_assignment')
    if assignment is not None:
        if coverage_policy(dataset_config) is None:raise ValueError('Cannot drop a frozen coverage policy during redraw')
        dataset_config=assigned_configuration(dataset_config,assignment)
    spec=sample_spec(np.random.default_rng(seed),seed=seed,dataset_config=dataset_config)
    if spec.get('sampling_assignment')!=assignment:raise ValueError('Scenario sampler did not preserve its coverage assignment')
    result=copy.deepcopy(journal)
    result['draws'].append(dict(generation=generation,
        scenario=dict(episode=journal['episode'],seed=seed,scenario_spec=spec),trigger=copy.deepcopy(trigger)))
    return commit(folder,result)


def exhausted(state,settings,rounds):
    return (state.get('candidate_offset',0)>=settings['route_candidates']
            or state.get('next_attempt',0)>=settings['geometry_attempts']
            or state.get('rounds_completed',0)>=rounds
            or state.get('last_failure')=='geometry_exhausted')

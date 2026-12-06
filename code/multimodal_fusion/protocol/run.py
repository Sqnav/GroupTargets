"""Freeze optical/RF/visual contracts without retraining or regenerating FFTs."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
from ..scripts.common import atomic_json,digest,sha_file
from ..scripts.query_radar import PROJECT,MODULE,episode_name,implementation_sha as d1_sha
from ..scripts.v2g import profile
from ..observer.query import validate_optical_center_reference
from .calibration import compatible_oof,fit_oof
from .coherence import matched_pulse_coherence


def transform_acceptance(instrument):
    """Small analytical tone control for transform sign/units, not real-IQ coherence."""
    source=PROJECT/'code/BS_echo/scripts/spectra.py'
    spec=importlib.util.spec_from_file_location('_fusion_native_spectra',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    grid=module.sampling_grid(instrument);q=int(instrument['iq_shape'][0]);pri=instrument['pulse_interval_s']
    wave=299792458./instrument['carrier_hz'];cases=[]
    for index in (-7,0,5):
        expected=index/(q*pri);velocity=-expected*wave/2
        tone=np.exp(-4j*np.pi*velocity*np.arange(q)*pri/wave)
        peak=float(grid['doppler_axis'][np.argmax(np.abs(np.fft.fftshift(np.fft.fft(tone))))])
        cases.append(dict(radial_velocity_m_s=velocity,expected_doppler_hz=expected,observed_peak_hz=peak))
    return dict(transform_convention_passed=all(np.isclose(c['expected_doppler_hz'],c['observed_peak_hz']) for c in cases),
        tone_cases=cases,spectra_implementation_sha256=sha_file(source),
        physical_velocity_axis_verified=False,real_mixed_IQ_coherence='not_certified',
        operational_policy='full Doppler search; velocity-conditioned interpolation disabled until physical acceptance',
        limitation='Analytical controls check FFT sign and units only; they do not certify pulse coherence in the actual mixed IQ.')


def run(args):
    data=Path(args.protocol_data_root);visual=Path(args.visual_root);out=Path(args.protocol_output)
    for source in (data,visual,Path(args.output),Path(args.radar_rectangular),Path(args.radar_hann)):
        if out.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(out.resolve()):
            raise ValueError('Protocol output must be separate from its sources')
    splits_path=Path(args.protocol_splits);splits=json.loads(splits_path.read_text())
    if splits['capture_protocol_sha256']!=sha_file(data/'protocol.json'):raise ValueError('Split dataset SHA mismatch')
    if set(splits['splits'])!={'train','validation'} or set(splits['splits']['train'])&set(splits['splits']['validation']):
        raise ValueError('Expected disjoint TRAIN/validation splits; no TEST split is added')
    available=sorted(p.name for p in (visual/'localization/prediction_results/current/predictions').glob('episode_*') if p.is_dir())
    names=args.episode or [n for n in available if int(n.split('_')[1])>=args.start]
    if args.count is not None:names=names[:args.count]
    if not names or len(set(names))!=len(names) or not set(names)<=set(available):raise ValueError('Invalid input-protocol episode selection')
    visual_profile=profile(visual);loc=json.loads((visual/'localization/prediction_results/current/manifest.json').read_text())
    current_root=Path(loc.get('binding',loc)['phase_output']);current=json.loads((current_root/'manifest.json').read_text())
    windows=['rectangular','hann'] if args.window=='both' else [args.window]
    sources={};radar_sources={};radar_summaries={};contracts={};instrument=None
    for window in windows:
        root=Path(args.radar_rectangular if window=='rectangular' else args.radar_hann)
        radar_summaries[window]=json.loads((root/'summary.json').read_text())
        if radar_summaries[window].get('status')!='complete':raise ValueError('Radar summary is incomplete')
        radar_sources[window]=dict(root=str(root.resolve()),summary_sha256=sha_file(root/'summary.json'))
    for name in names:
        root=data/name
        capture={r['frame_idx']:r for r in map(json.loads,(root/'frames.jsonl').read_text().splitlines())}
        echoes={r['frame_idx']:r for r in map(json.loads,(root/'echoes/frames.jsonl').read_text().splitlines())}
        metadata=json.loads((root/'echoes/metadata.json').read_text())
        contract=validate_optical_center_reference(metadata,capture,echoes)
        # Store only the coordinate receipt; body positions remain separately in source records.
        contract.pop('reference_body_positions_ned_m',None);contracts[name]=contract
        sources[name]={f:sha_file(root/f) for f in ('frames.jsonl','metadata.json','echoes/frames.jsonl','echoes/metadata.json')}
        for window in windows:
            declared=radar_summaries[window]['sources'][name]
            for key,relative in (('frames_sha256','echoes/frames.jsonl'),('metadata_sha256','echoes/metadata.json')):
                if declared[key]!=sources[name][relative]:raise ValueError('Radar/capture optical source binding differs: '+name)
        rf=metadata.get('rf_instrument',metadata.get('provenance',{}).get('config',{}))
        rf={key:rf[key] for key in ('iq_shape','carrier_hz','bandwidth_hz','pulse_interval_s')}
        if instrument is None:instrument=rf
        elif instrument!=rf:raise ValueError('Selected episodes have different RF instruments')
    controls=transform_acceptance(instrument)
    audits=[]
    # A small fixed evenly spaced sample; never scan or regenerate the entire dataset.
    for index in np.unique(np.linspace(0,len(names)-1,min(args.physical_audit_frames,len(names)),dtype=int)):
        name=names[index];root=data/name
        rows=list(map(json.loads,(root/'echoes/frames.jsonl').read_text().splitlines()))
        row=rows[len(rows)//2];reference=row['observer_reference'];metadata=json.loads((root/'echoes/metadata.json').read_text())
        if reference.get('near_field'):
            audits.append(dict(episode_id=name,frame_idx=row['frame_idx'],status='skipped_near_field_requires_exact_array_model'));continue
        iq_path=(root/'echoes'/row['iq_path']).resolve()
        if not iq_path.is_relative_to((root/'echoes').resolve()) or sha_file(iq_path)!=row['iq_sha256']:
            raise ValueError('Physical audit IQ identity differs: '+name)
        basis=np.asarray(metadata['array_basis_in_ned']);station=np.asarray(row['station_position_ned_m'])
        p=(np.asarray(reference['position_ned_m'])-station)@basis
        velocity=np.asarray(reference['velocity_ned_m_s'])@basis
        result=matched_pulse_coherence(np.load(iq_path,allow_pickle=False),p,velocity,instrument)
        audits.append(dict(episode_id=name,frame_idx=row['frame_idx'],iq_sha256=row['iq_sha256'],status='diagnostic_only',**result))
    controls.update(real_mixed_IQ_audit=audits,audit_uses_reference_for_offline_validation_only=True)
    sigma=dict(status='uncalibrated',scale=None,validation_used_for_fit=False,reason='No compatible TRAIN OOF source supplied')
    candidates=[Path(args.sigma_oof_root)] if args.sigma_oof_root else sorted((visual/'localization/validation_oof_cache').glob('*'))
    rejected=[];calibration=None
    if args.sigma_calibration_file:
        certificate=Path(args.sigma_calibration_file);calibration=json.loads(certificate.read_text())
        signature=calibration.pop('content_sha256')
        if digest(calibration)!=signature or calibration.get('status')!='calibrated' or calibration.get('validation_used_for_fit') is not False:
            raise ValueError('Invalid prepared TRAIN OOF calibration certificate')
        if any(calibration.get(k)!=current[k] for k in ('checkpoint_sha','detector_sha','protocol_sha256')) or calibration.get('split_manifest_digest')!=digest(splits):
            raise ValueError('Prepared sigma certificate belongs to different frozen inputs')
        if not set(calibration['fit_episode_ids'])<=set(splits['splits']['train']):raise ValueError('Prepared sigma includes non-TRAIN episodes')
        for path,sha in calibration['sources'].items():
            if sha_file(path)!=sha:raise ValueError('Prepared sigma source changed: '+path)
        calibration['content_sha256']=signature
        sigma={k:v for k,v in calibration.items() if k not in ('sources','fit_episode_ids')}
    for root in ([] if calibration is not None else candidates):
        try:
            compatible_oof(root,current,splits)
            calibration=fit_oof(root,current,splits,data,splits_path)
            sigma={k:v for k,v in calibration.items() if k not in ('sources','fit_episode_ids')};break
        except (OSError,ValueError,KeyError) as error:rejected.append(dict(source=str(root),reason=str(error)))
    sigma['rejected_sources']=rejected
    if args.sigma_oof_root and calibration is None:raise ValueError('Supplied sigma OOF source rejected: '+str(rejected))
    acceptance=dict(optical_center_reference='passed',optical_episodes=len(contracts),
        optical_frames=sum(v['validated_frames'] for v in contracts.values()),
        maximum_optical_position_error_m=max(v['maximum_position_error_m'] for v in contracts.values()),
        sigma=sigma,doppler=controls,physical_acceptance_complete=False)
    binding=dict(schema='frozen_radar_visual_input_protocol_v1',visual_profile=visual_profile,
        current_checkpoint_sha=current['checkpoint_sha'],current_detector_sha=current['detector_sha'],
        protocol_sha256=sha_file(data/'protocol.json'),split_sha256=sha_file(splits_path),
        split_counts={k:len(v) for k,v in splits['splits'].items()},episodes=names,sources=sources,
        radar=radar_sources,query_config_sha256=digest(json.loads(Path(args.config).read_text())),query_config_file_sha256=sha_file(args.config),
        implementation_sha256=digest({p.name:sha_file(p) for p in Path(__file__).parent.glob('*.py')}),
        observer_contract_sha256=sha_file(MODULE/'observer/query.py'))
    binding['d1_implementation_sha256']=d1_sha()
    binding['d2_sources_sha256']=digest({p.name:sha_file(p) for p in (MODULE/'diagnostics').glob('*.py')})
    manifest=dict(status='frozen_with_limitations',binding=binding,acceptance=acceptance,
        GT_used_as_query_input=False,TEST_added=False,trained_network=False,FFT_regenerated=False)
    manifest['content_sha256']=digest(manifest)
    if args.check_only:
        try:old=json.loads((out/'manifest.json').read_text())
        except OSError:return 1
        return 0 if old==manifest else 1
    out.mkdir(parents=True,exist_ok=True);atomic_json(out/'manifest.json',manifest)
    if calibration is not None:atomic_json(out/'sigma_calibration.json',calibration)
    # Never leave a stale accepted scale beside an uncalibrated current protocol.
    else:(out/'sigma_calibration.json').unlink(missing_ok=True)
    rejected_text='；'.join(item['reason'] for item in rejected) or sigma.get('reason','none')
    text=['# 视觉—雷达输入协议验收','',
        f'训练/验证：{binding["split_counts"]}；不新增 TEST。',
        f'观察机光心来源校验：{len(contracts)} 段通过，最大位置差 {acceptance["maximum_optical_position_error_m"]:.9g} m。',
        f'σ：{sigma["status"]}。旧来源拒绝原因：{rejected_text}。',
        'Doppler：FFT 符号与单位的合成控制检查通过；实际混合 IQ 相干性尚未验收，继续全 Doppler 搜索并禁用速度条件插值。',
        f'混合 IQ 小样相干性审计：{len(audits)} 帧，数值保存在 manifest.json 的 acceptance.doppler.real_mixed_IQ_audit；不能用少量观察机样本替代全体成员的物理验收。',
        '导航来源是 AirSim 报告相机位姿，不等价于已建模真实导航噪声。观察机支持是几何先验，不是可直接扣除的独立功率。',
        'Phase E 可生成带这些限制的探索性共享证据；本清单不宣称物理验收全部完成。',
        '若以后启用校准 σ 或已验收速度先验，D1/D2/共享证据均必须随配置及来源 SHA 失效重算。',
        f'清单 SHA：`{manifest["content_sha256"]}`。','']
    (out/'INPUT_PROTOCOL_CN.md').write_text('\n'.join(text))
    print(f'[protocol] Optical center passed ({len(contracts)} episodes); sigma={sigma["status"]}; real-IQ Doppler=not_certified',flush=True)
    return 0


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol-output',default=str(PROJECT/'results/joint_processing/input_protocol'))
    p.add_argument('--protocol-data-root',default=str(PROJECT/'data'))
    p.add_argument('--protocol-splits',default=str(PROJECT/'code/uav_vision/configs/dataset_split.json'))
    p.add_argument('--sigma-oof-root')
    p.add_argument('--sigma-calibration-file')
    p.add_argument('--physical-audit-frames',type=int,default=6)
    p.add_argument('--visual-root',default=str(PROJECT/'results/uav_vision'))
    p.add_argument('--output',default=str(PROJECT/'results/joint_processing/radar_queries'))
    p.add_argument('--radar-rectangular',default=str(PROJECT/'results/BS_echo/radar_spectra'))
    p.add_argument('--radar-hann',default=str(PROJECT/'results/BS_echo/radar_spectra_hann'))
    p.add_argument('--config',default=str(MODULE/'configs/queries.json'))
    p.add_argument('--window',choices=('rectangular','hann','both'),default='both')
    p.add_argument('--episode',action='append',type=episode_name)
    p.add_argument('--frame',action='append',type=int)
    p.add_argument('--start',type=int,default=1);p.add_argument('--count',type=int)
    p.add_argument('--check-only',action='store_true')
    args,_=p.parse_known_args(argv)
    if args.physical_audit_frames<0:p.error('physical-audit-frames must be nonnegative')
    return run(args)

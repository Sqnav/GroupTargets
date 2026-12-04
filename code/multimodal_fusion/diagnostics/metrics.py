"""D2 labels, exact overlaps and tie-aware ranking. Never update predictions."""
from collections import Counter,defaultdict
import numpy as np
from ..scripts.geometry import C
from .windows import WindowGeometry


def finite_summary(values):
    x=np.asarray(values,float);x=x[np.isfinite(x)]
    return dict(count=len(x),mean=float(x.mean()) if len(x) else None,
        rmse=float(np.sqrt(np.mean(x*x))) if len(x) else None,
        p50=float(np.quantile(x,.5)) if len(x) else None,p95=float(np.quantile(x,.95)) if len(x) else None,
        p99=float(np.quantile(x,.99)) if len(x) else None)


def observer_windows(observer,record,geometry):
    meta=dict(available=False,source='echo metadata ground-truth RF reference; offline diagnostic only',included_in_group=False)
    if not observer or not observer.get('included_in_iq',False):return ((),(),(),()),((),(),(),()),meta
    coord=record['coordinate_transform'];position=(np.asarray(observer['position_ned_m'])-coord['origin_ned'])@np.asarray(coord['basis_columns_in_ned'])
    if 'position_array_m' in observer and not np.allclose(position,observer['position_array_m'],atol=1e-5,rtol=0):raise ValueError('Observer coordinate reference differs')
    r=float(np.linalg.norm(position))
    if not np.isfinite(r) or r<=0:return ((),(),(),()),((),(),(),()),meta
    uv=position[1:]/r;apparent=float(observer.get('apparent_range_m',r))
    fd=observer.get('apparent_doppler_hz')
    if fd is None and observer.get('velocity_ned_m_s') is not None:
        velocity=np.asarray(observer['velocity_ned_m_s'])@np.asarray(coord['basis_columns_in_ned'])
        fd=-2*float(position@velocity/r)/(C/record['radar_processing']['carrier_hz'])
    fd=np.nan if fd is None else float(fd)
    axis=geometry.axes[1];band=axis[-1]+axis[1]-axis[0]
    verified=bool(record['semantics']['velocity_axis_verified'])
    use_prior=bool(np.isfinite(fd) and axis[0]<=fd<band and (verified or record['config']['allow_unverified_doppler_prior']))
    query=[apparent,fd,*uv]
    core=geometry.around(query,record['config']['local_half_width_bins'],not use_prior)
    halo=geometry.around(query,record['config']['background_half_width_bins'],not use_prior)
    meta.update(available=bool(geometry.count(core)),object_id=observer.get('object_id'),position_reference=observer.get('position_reference'),
        position_base_local=position,query_r_fD_u_v=query,physical_range_m=r,front_back_ambiguous=bool(observer.get('front_back_ambiguity',True)),
        range_aliased=bool(observer.get('range_aliased',False)),doppler_aliased=bool(observer.get('doppler_aliased',False)),
        doppler_search='visual-compatible local window' if use_prior else 'full Doppler axis',physical_velocity_axis_verified=verified,
        core_bin_count=geometry.count(core),halo_bin_count=geometry.count(halo),
        interpretation='geometric potential interference, not isolated observer power or causal attribution')
    return core,halo,meta


def ranking(error,feature,config):
    eligible=np.isfinite(error)&np.isfinite(feature)
    if eligible.sum()<2:return None
    e=error[eligible];score=feature[eligible];best=score.max()
    top=np.isclose(score,best,rtol=config['feature_tie_rtol'],atol=0)
    oracle=float(error[np.isfinite(error)].min());correct=np.isclose(e,oracle,rtol=0,atol=config['depth_tie_atol_m'])
    return dict(eligible_candidates=len(e),top_tie_count=int(top.sum()),oracle_top1_credit=float(correct[top].mean()),
        expected_abs_depth_error_m=float(e[top].mean()),oracle_abs_depth_error_m=oracle,
        regret_m=max(0.,float(e[top].mean())-oracle),uniform_oracle_credit=float(correct.mean()),
        within_tolerance={str(t):float((e[top]<=t).mean()) for t in config['depth_tolerances_m']})


def feature_statistics(features,errors,config):
    """All 24 features; fixed higher-score orientation, no DEV sign selection."""
    f=features.shape[-1];out=np.zeros((f,2,3));pair=np.zeros((f,3),np.int64)
    labels=np.isfinite(errors);good=abs(errors)<=config['feature_positive_depth_tolerance_m']
    for j in range(f):
        values=features[:,:,j];valid=np.isfinite(values)&labels
        for group,mask in enumerate((valid&good,valid&~good)):
            x=values[mask];out[j,group]=[len(x),x.sum(),np.square(x).sum()]
        for a in range(errors.shape[1]):
            for b in range(a+1,errors.shape[1]):
                keep=valid[:,a]&valid[:,b]&(abs(abs(errors[:,a])-abs(errors[:,b]))>config['depth_tie_atol_m'])
                da=values[keep,a];db=values[keep,b]
                ties=np.isclose(da,db,rtol=config['feature_tie_rtol'],atol=0)
                concordant=(da-db)*(abs(errors[keep,a])-abs(errors[keep,b]))<0
                pair[j]+=[int((concordant&~ties).sum()),int((~concordant&~ties).sum()),int(ties.sum())]
    return out,pair


def analyze_frame(record,arrays,gt,gt_ids,matching,observer,config,observer_query):
    n,k=arrays['candidate_depth_m'].shape
    geometry=WindowGeometry([arrays[key] for key in ('range_axis','doppler_axis','u_axis','v_axis')],arrays['rd_valid'],arrays['ae_valid'])
    matrices,keys=geometry.analyze([m['candidates'] for m in record['members']],k)
    observer_record,observer_arrays=observer_query
    def union_overlap(ids):
        shared=np.asarray([len(np.intersect1d(geometry.cells(key),ids,assume_unique=True)) for key in keys])
        counts=np.asarray([geometry.count(key) for key in keys])
        fraction=np.divide(shared,counts,out=np.full(len(keys),np.nan),where=(counts>0)&(len(ids)>0))
        iou=np.divide(shared,counts+len(ids)-shared,out=np.full(len(keys),np.nan),where=(counts>0)&(len(ids)>0))
        return fraction,iou
    obs_fraction,obs_iou=union_overlap(observer_arrays['core_bin_ids']);halo_fraction,_=union_overlap(observer_arrays['halo_bin_ids'])
    support=observer_record['support'];nav=observer_record['navigation']
    obs_info=dict(available=support['valid'],cpi_valid=support['cpi_valid'],cpi_status=support['cpi_status'],
        source='causal reported self navigation, independent of member GT',velocity_valid=nav['velocity_valid'],
        core_bin_count=len(observer_arrays['core_bin_ids']),halo_bin_count=len(observer_arrays['halo_bin_ids']),
        interpretation='potential support-region interference; not isolated observer power')
    oracle_core,_,reference=observer_windows(observer,record,geometry)
    oracle_fraction,_=geometry.observer_overlap(keys,oracle_core)
    reference['navigation_position_error_m']=float(np.linalg.norm(np.asarray(nav['position_base_local'])-reference['position_base_local'])) if reference['available'] else None
    if reference['available'] and observer.get('velocity_ned_m_s') is not None:
        from ..observer.query import cpi_support
        velocity=np.asarray(observer['velocity_ned_m_s'])@np.asarray(record['coordinate_transform']['basis_columns_in_ned'])
        oracle_nav=dict(position_base_local=reference['position_base_local'],velocity_base_local=velocity,velocity_valid=bool(np.isfinite(velocity).all()))
        oracle=cpi_support(record,oracle_nav,geometry);oracle_ids=oracle['core_ids']
        shared=len(np.intersect1d(observer_arrays['core_bin_ids'],oracle_ids,assume_unique=True))
        reference['CPI_region_recall']=shared/len(oracle_ids) if len(oracle_ids) else None
        reference['navigation_velocity_error_m_s']=float(np.linalg.norm(np.asarray(nav['velocity_base_local'])-velocity)) if nav['velocity_valid'] else None
        oracle_counts=np.asarray([len(np.intersect1d(geometry.cells(key),oracle_ids,assume_unique=True)) for key in keys])
        counts=np.asarray([geometry.count(key) for key in keys])
        oracle_fraction=np.divide(oracle_counts,counts,out=np.full(len(keys),np.nan),where=(counts>0)&(len(oracle_ids)>0))
    obs_info['reference_evaluation']=reference
    obs_fraction=obs_fraction.reshape(n,k);halo_fraction=halo_fraction.reshape(n,k)
    matrices.update(observer_core_fraction=obs_fraction,observer_core_iou=obs_iou.reshape(n,k),observer_halo_fraction=halo_fraction,
        observer_GT_reference_fraction=oracle_fraction.reshape(n,k),
        track_ids=arrays['track_ids'],detection_uids=arrays['detection_uids'])
    valid=arrays['candidate_valid'].astype(bool)
    origin=arrays['ray_origin'];direction=arrays['ray_direction'];rho=np.sum((gt-origin)*direction,axis=1)
    label_valid=np.isfinite(gt).all(axis=1)&np.isfinite(rho)&(rho>0)&np.isfinite(direction).all(axis=1)
    error=arrays['candidate_depth_m']-rho[:,None]
    error=np.where(valid&label_valid[:,None],error,np.nan)
    position_error=np.linalg.norm(arrays['candidate_position_3d']-gt[:,None,:],axis=2)
    position_error=np.where(valid&label_valid[:,None],position_error,np.nan)
    matrices.update(rho_gt_m=rho,gt_position_base_local=gt,candidate_depth_error_m=error,candidate_position_error_m=position_error)
    entries=[];names=arrays['feature_names'].tolist()
    feature_values=np.where(arrays['feature_valid']&valid[:,:,None],arrays['features'],np.nan)
    feature_stats,pair_stats=feature_statistics(feature_values,error,config)
    all_pair=matrices['member_union_iou'][np.triu_indices(n,1)]
    observer_overlap=obs_fraction[np.isfinite(obs_fraction)]
    for i,member in enumerate(record['members']):
        errors=abs(error[i]);finite=np.isfinite(errors);supported=arrays['candidate_depth_m'][i,valid[i]]
        within=matrices['candidate_iou'][i,:,i,:][np.triu_indices(k,1)]
        cross=np.delete(matrices['member_union_iou'][i],i);cross=cross[np.isfinite(cross)]
        transverse=float(np.linalg.norm(gt[i]-(origin[i]+rho[i]*direction[i]))) if label_valid[i] else None
        interval=bool(label_valid[i] and len(supported) and supported.min()<=rho[i]<=supported.max())
        row=dict(track_id=member['track_id'],detection_uid=member['detection_uid'],gt_id=gt_ids[i],matched=gt_ids[i] is not None,
            label_valid=bool(label_valid[i]),rho_gt_m=rho[i] if label_valid[i] else None,visual_depth_mean_m=member['depth_mean_m'],
            visual_abs_depth_error_m=abs(member['depth_mean_m']-rho[i]) if label_valid[i] and member['depth_mean_m'] is not None else None,
            candidate_depth_m=arrays['candidate_depth_m'][i],candidate_abs_depth_error_m=errors,
            nearest_abs_depth_error_m=float(errors[finite].min()) if finite.any() else None,
            nearest_position_error_m=float(position_error[i,np.isfinite(position_error[i])].min()) if np.isfinite(position_error[i]).any() else None,
            transverse_ray_error_m=transverse,interval_covered=interval,
            discrete_covered={str(t):bool(finite.any() and errors[finite].min()<=t) for t in config['depth_tolerances_m']},
            valid_candidates=int(valid[i].sum()),unique_raw_windows=int(matrices['unique_raw_windows'][i]),
            unique_effective_windows=int(matrices['unique_effective_windows'][i]),
            mean_within_candidate_iou=float(np.nanmean(within)) if np.isfinite(within).any() else None,
            maximum_cross_member_union_iou=float(cross.max()) if len(cross) else None,
            observer_core_fraction=obs_fraction[i],observer_halo_fraction=halo_fraction[i],rankings={})
        if label_valid[i]:
            for name in config['ranking_features']:
                row['rankings'][name]=ranking(errors,feature_values[i,:,names.index(name)],config)
        entries.append(row)
    frame=dict(episode_id=record['episode_id'],frame_idx=record['frame_idx'],physical_time_s=record['physical_time_s'],
        matching=matching,members=entries,observer=obs_info,
        member_pair_iou=all_pair,observer_candidate_fractions=observer_overlap,
        feature_group_sufficient_statistics=feature_stats,feature_pair_counts=pair_stats,
        feature_names=names,uncertainty=record['uncertainty'],physical_velocity_axis_verified=record['semantics']['velocity_axis_verified'])
    return frame,matrices


class Accumulator:
    def __init__(self):
        self.count=Counter();self.values=defaultdict(list);self.coverage=Counter();self.ranks=defaultdict(lambda:defaultdict(list))
        self.features=np.zeros((24,2,3));self.pairs=np.zeros((24,3),np.int64);self.names=None

    def add(self,frame):
        self.count.update(frames=1,gt=frame['matching']['gt_count'],matched=frame['matching']['matched'],
            missed_gt=frame['matching']['missed_gt'],unmatched_detections=frame['matching']['unmatched_detections'])
        self.names=frame['feature_names'];self.features+=np.asarray(frame['feature_group_sufficient_statistics']);self.pairs+=np.asarray(frame['feature_pair_counts'],np.int64)
        pair=np.asarray(frame['member_pair_iou'],float);pair=pair[np.isfinite(pair)]
        self.count.update(member_pairs=len(pair),overlapping_member_pairs=int((pair>0).sum()))
        self.values['member_union_iou'].extend(pair.tolist())
        observer=np.asarray(frame['observer_candidate_fractions'],float)
        self.count['observer_cpi_valid_frames']+=int(frame['observer']['cpi_valid'])
        self.count['observer_position_only_frames']+=int(not frame['observer']['cpi_valid'])
        reference=frame['observer']['reference_evaluation']
        for key in ('CPI_region_recall','navigation_position_error_m','navigation_velocity_error_m_s'):
            if reference.get(key) is not None:self.values['observer_'+key].append(reference[key])
        self.count.update(observer_valid_candidates=len(observer),observer_overlap_candidates=int((observer>0).sum()))
        self.values['observer_candidate_fraction'].extend(observer.tolist())
        for row in frame['members']:
            self.count.update(members=1,valid_candidates=row['valid_candidates'])
            if row['valid_candidates']:
                self.count['members_with_valid_candidates']+=1
                self.count[f"unique_effective_{row['unique_effective_windows']}"]+=1
            for key in ('mean_within_candidate_iou','maximum_cross_member_union_iou','nearest_abs_depth_error_m',
                'nearest_position_error_m','transverse_ray_error_m','visual_abs_depth_error_m'):
                if row[key] is not None:self.values[key].append(row[key])
            if row['label_valid']:
                self.count['labels_valid']+=1;self.coverage['interval']+=int(row['interval_covered'])
                for tolerance,covered in row['discrete_covered'].items():self.coverage[tolerance]+=int(covered)
            for name,result in row['rankings'].items():
                if result is not None:
                    for key in ('oracle_top1_credit','expected_abs_depth_error_m','oracle_abs_depth_error_m','regret_m','uniform_oracle_credit','top_tie_count'):
                        self.ranks[name][key].append(result[key])

    def result(self):
        labels=self.count['labels_valid'];gt=self.count['gt']
        cover={key:dict(successes=value,among_matched_valid=value/labels if labels else None,
            among_all_gt=value/gt if gt else None) for key,value in self.coverage.items()}
        feature={}
        for i,name in enumerate(self.names or []):
            groups={}
            for j,group in enumerate(('within_depth_tolerance','outside_depth_tolerance')):
                n,total,square=self.features[i,j];mean=total/n if n else None
                groups[group]=dict(count=int(n),mean=mean,std=float(np.sqrt(max(0,square/n-mean*mean))) if n else None)
            concordant,discordant,ties=self.pairs[i];total=concordant+discordant+ties
            feature[name]=dict(groups=groups,pair_count=int(total),higher_is_closer_credit=float((concordant+.5*ties)/total) if total else None,
                tied_feature_pair_fraction=float(ties/total) if total else None)
        return dict(counts=dict(self.count),coverage=cover,statistics={k:finite_summary(v) for k,v in self.values.items()},
            member_pair_overlap_rate=self.count['overlapping_member_pairs']/self.count['member_pairs'] if self.count['member_pairs'] else None,
            observer_geometric_overlap_rate=self.count['observer_overlap_candidates']/self.count['observer_valid_candidates'] if self.count['observer_valid_candidates'] else None,
            ranking={name:{key:finite_summary(values) for key,values in group.items()} for name,group in self.ranks.items()},feature_statistics=feature)

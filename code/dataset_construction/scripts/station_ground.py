"""Fixed 10 m station height above queried City10 ground, without RF LOS tests."""
from collections import OrderedDict
from functools import lru_cache
import copy
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

HEIGHT_AGL_M = 10.0
HEIGHT_REFERENCE = 'local_ground'
HEIGHT_FIELDS = ('height_reference', 'height_agl_m', 'ground_z_ned_m')
HANDOVER_VERSION = 'monostatic_handover_v1'


def handover_policy(config):
    """Decode a frozen historical schedule contract; new planning is single-station."""
    value=config.get('station_handover',{})
    if not isinstance(value,dict):raise ValueError('Invalid station_handover policy')
    if 'enabled' in value and type(value['enabled']) is not bool:raise ValueError('station_handover.enabled must be boolean')
    if not value.get('enabled',False):return None
    result=dict(dict(enabled=True,version=HANDOVER_VERSION,max_stations=3,
                     min_segment_frames=10,overlap_frames=2),**value)
    if result['version']!=HANDOVER_VERSION:raise ValueError('Unsupported station handover version')
    for key,low,high in (('max_stations',1,3),('min_segment_frames',2,100000),('overlap_frames',0,100000)):
        if type(result[key]) is not int or not low<=result[key]<=high:
            raise ValueError('Invalid station_handover.'+key)
    if result['overlap_frames']>=result['min_segment_frames']:
        raise ValueError('Handover overlap must be shorter than a service segment')
    return result


def handover_source_sha256():
    root=Path(__file__).resolve().parent
    return {name:hashlib.sha256((root/name).read_bytes()).hexdigest()
            for name in ('station_ground.py','generate_echoes_fast.py')}


def validate_handover(station,frame_count=None,ground=None,check_ground=False,check_sources=True):
    """Validate frozen fixed sites and a partition into at most three blocks.

    Every station is used once. overlap_frames is the number of frames on each
    side of a switch where both adjacent stations must independently qualify.
    These extra frames are validation probes; only the scheduled site emits IQ.
    """
    if not isinstance(station,dict):raise ValueError('Station must be a mapping')
    h=station.get('handover')
    if h is None:return None
    if not isinstance(h,dict):raise ValueError('Invalid frozen handover')
    p=handover_policy(dict(station_handover=dict(enabled=True,**{key:h.get(key) for key in
        ('version','max_stations','min_segment_frames','overlap_frames')})))
    total=h.get('frame_count')
    if type(total) is not int or total<2 or (frame_count is not None and total!=frame_count):
        raise ValueError('Handover frame count differs from trajectory')
    if h.get('noise_stream')!='station_specific_seed_v1':raise ValueError('Unknown handover noise stream')
    if check_sources and h.get('implementation_sha256')!=handover_source_sha256():
        raise ValueError('Handover implementation changed; preserve frozen plan/IQ and migrate explicitly')
    table,segments=h.get('stations'),h.get('segments')
    if (not isinstance(table,list) or not isinstance(segments,list) or not table or
        len(table)!=len(segments) or len(table)>p['max_stations']):
        raise ValueError('Handover requires one to three distinct used station blocks')
    ids=[];positions=[]
    checker=ground if isinstance(ground,StationGround) else StationGround(ground) if check_ground else None
    for site in table:
        if not isinstance(site,dict) or 'handover' in site:raise ValueError('Invalid handover station table')
        sid=site.get('station_id')
        if not isinstance(sid,str) or re.fullmatch(r'bs_[0-9]{2}',sid) is None or sid in ids:
            raise ValueError('Station IDs must be unique bs_XX identifiers')
        xyz=np.asarray(site.get('position_ned_m'),dtype=float)
        if xyz.shape!=(3,) or not np.isfinite(xyz).all() or any(np.array_equal(xyz,v) for v in positions):
            raise ValueError('Handover sites require distinct finite physical positions')
        heading=site.get('heading_deg')
        if type(heading) not in (float,int) or not math.isfinite(heading):raise ValueError('Invalid station heading')
        if site.get('height_reference')!=HEIGHT_REFERENCE or site.get('height_agl_m')!=HEIGHT_AGL_M:
            raise ValueError('Handover station needs its frozen local-ground AGL10 record')
        ground_z=site.get('ground_z_ned_m')
        if type(ground_z) not in (int,float) or not math.isfinite(ground_z) or abs(xyz[2]-(ground_z-HEIGHT_AGL_M))>1e-6:
            raise ValueError('Handover station height disagrees with its ground record')
        if checker is not None:checker.validate(site)
        ids.append(sid);positions.append(xyz)
    cursor=0;used=[]
    for segment in segments:
        if not isinstance(segment,dict):raise ValueError('Invalid handover segment')
        sid=segment.get('station_id');start=segment.get('start_frame');end=segment.get('end_frame_exclusive')
        if sid not in ids or sid in used:raise ValueError('Handover station reuse/unknown station is forbidden')
        if (type(start) is not int or type(end) is not int or start!=cursor or end>total or
                end-start<p['min_segment_frames']):
            raise ValueError('Handover segments must partition all frames with minimum dwell')
        used.append(sid);cursor=end
    if cursor!=total or set(used)!=set(ids):raise ValueError('Handover does not cover every frame exactly once')
    first=table[ids.index(segments[0]['station_id'])]
    for key in ('position_ned_m','heading_deg',*HEIGHT_FIELDS):
        if station.get(key)!=first.get(key):raise ValueError('Outer station differs from first service station: '+key)
    return h


def station_for_frame(station,frame_index,frame_count=None):
    # Coordinate readers may inspect an archived schedule after code changes;
    # generation/provenance entry points enforce the implementation fingerprint.
    h=validate_handover(station,frame_count,check_sources=False)
    if h is None:return station
    if type(frame_index) is not int or not 0<=frame_index<h['frame_count']:raise ValueError('Invalid handover frame index')
    sid=next(s['station_id'] for s in h['segments'] if s['start_frame']<=frame_index<s['end_frame_exclusive'])
    return next(site for site in h['stations'] if site['station_id']==sid)


def required_station_frames(station,frame_count):
    h=validate_handover(station,frame_count)
    if h is None:raise ValueError('Required station masks need a frozen handover')
    masks={site['station_id']:np.zeros(frame_count,dtype=bool) for site in h['stations']}
    for segment in h['segments']:
        masks[segment['station_id']][segment['start_frame']:segment['end_frame_exclusive']]=True
    overlap=h['overlap_frames']
    for left,right in zip(h['segments'],h['segments'][1:]):
        boundary=right['start_frame'];start=max(0,boundary-overlap);end=min(frame_count,boundary+overlap)
        masks[left['station_id']][start:end]=True;masks[right['station_id']][start:end]=True
    return masks


def station_noise_seed(config,site):
    payload=dict(base_seed=config['seed'],station_id=site['station_id'],
                 position_ned_m=site['position_ned_m'],heading_deg=site['heading_deg'])
    encoded=json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8],'big')


def per_station_geometry(trajectory,config,radar,station):
    """Original physical model, with per-frame validity and world velocities.

    A station may be invalid outside its assigned interval. Do not truncate a
    trajectory before differentiation or differentiate coordinates across sites.
    """
    from range_separation import C
    pos=np.asarray(trajectory['positions'],dtype=float)
    if pos.ndim!=3 or pos.shape[0]<2 or pos.shape[2]!=3 or not np.isfinite(pos).all():
        raise ValueError('Station geometry needs at least two finite world-position frames')
    xyz=np.asarray(station['position_ned_m'],float);heading=math.radians(station['heading_deg'])
    if xyz.shape!=(3,) or not np.isfinite(xyz).all():raise ValueError('Invalid fixed station position')
    velocity=np.empty_like(pos);velocity[:-1]=np.diff(pos,axis=0)/config['frame_interval_s'];velocity[-1]=velocity[-2]
    c,s=math.cos(heading),math.sin(heading);basis=np.array([[c,-s,0.],[s,c,0.],[0.,0.,-1.]])
    relative=pos-xyz;local=relative@basis;ranges=np.linalg.norm(relative,axis=-1)
    safe=np.maximum(ranges,np.finfo(float).tiny)
    radial=np.sum(relative*velocity,axis=-1)/safe
    limit=C*config['iq_shape'][1]/(2*radar.bandwidth_hz);speed=radar.wavelength/(4*radar.pulse_interval_s)
    cpi=(config['iq_shape'][0]-1)*radar.pulse_interval_s
    range_fraction=np.max(np.abs(radial)*cpi,axis=1)/(C/(2*radar.bandwidth_hz))
    angular_fraction=np.max(np.linalg.norm(velocity,axis=-1)*cpi/safe,axis=1)/min(2/config['iq_shape'][2],2/config['iq_shape'][3])
    valid=np.all((local[...,0]>0)&(ranges>0)&(ranges<limit)&(np.abs(radial)<speed),axis=1)
    valid&=(range_fraction<=.25)&(angular_fraction<=.25)
    geo=dict(local=local,ranges=ranges,radial=radial,velocity=velocity,basis=basis,
             range_limit=limit,velocity_limit=speed,
             range_migration_resolution_fraction=float(range_fraction.max()),
             direction_change_resolution_fraction=float(angular_fraction.max()),
             frame_range_migration_fraction=range_fraction,frame_direction_change_fraction=angular_fraction)
    return geo,valid


@lru_cache(maxsize=1)
def _default_ground():
    from ground_surface import default_ground
    return default_ground()


def get_ground_surface():
    """Share the same process-local mesh with observer and station planning."""
    return _default_ground()


class StationGround:
    """Reuse the mesh and exact XY queries; never interpolate ground heights."""
    def __init__(self, ground=None, cache_size=8192):
        if type(cache_size) is not int or cache_size < 1:
            raise ValueError('Station ground cache size must be a positive integer')
        self.ground = ground
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.queries = self.cache_hits = self.ground_queries = self.invalid_queries = 0

    def position(self, xy_ned):
        xy = np.asarray(xy_ned, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError('Station XY must contain two finite NED coordinates')
        self.queries += 1
        key = tuple(map(float, xy))
        if key in self.cache:
            self.cache_hits += 1
            value, error = self.cache.pop(key)
            self.cache[key] = value, error
        else:
            if self.ground is None:
                self.ground = _default_ground()
            self.ground_queries += 1
            try:
                # GroundSurface uses planner XYZ; AirSim NED flips both Y and Z.
                value = float(self.ground.height([key[0], -key[1]]))
                if not math.isfinite(value):
                    raise ValueError('Ground query returned a nonfinite height')
                error = None
            except ValueError as exc:
                value, error = None, str(exc)
            self.cache[key] = value, error
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        if error is not None:
            self.invalid_queries += 1
            raise ValueError('No valid station ground: ' + error)
        return dict(position_ned_m=[key[0], key[1], -(value + HEIGHT_AGL_M)],
                    height_reference=HEIGHT_REFERENCE, height_agl_m=HEIGHT_AGL_M,
                    ground_z_ned_m=-value,
                    ground_surface_source=dict(
                        vertices=str(self.ground.vertices_path), faces=str(self.ground.faces_path),
                        method='vertical mesh intersection; conservative open-ground query',
                        query_coordinate_system='planner XYZ = NED * [1,-1,-1]'))

    def validate(self, station):
        """Measure AGL of a fixed station; do not move it or mutate its record."""
        if not isinstance(station, dict):
            raise ValueError('Station must be a mapping')
        xyz = np.asarray(station.get('position_ned_m'), dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError('Fixed station must have three finite NED coordinates')
        measured = self.position(xyz[:2])
        if abs(float(xyz[2]) - measured['position_ned_m'][2]) > 1e-6:
            actual = measured['ground_z_ned_m'] - float(xyz[2])
            raise ValueError(f'Fixed station must be 10m above local ground; measured {actual:.9f}m; '
                             'preserve the original station and replan explicitly')
        if any(key in station for key in HEIGHT_FIELDS):
            if station.get('height_reference') != HEIGHT_REFERENCE:
                raise ValueError('Invalid station ground height reference')
            for key in ('height_agl_m', 'ground_z_ned_m'):
                value = station.get(key)
                if (type(value) not in (int, float) or not math.isfinite(value)
                        or abs(value - measured[key]) > 1e-6):
                    raise ValueError('Station recorded ' + key + ' differs from queried local ground')
        # Validation never snaps a valid fixed coordinate to the queried height.
        measured['position_ned_m'] = xyz.tolist()
        return measured

    def statistics(self):
        return dict(queries=self.queries, cache_hits=self.cache_hits,
                    ground_queries=self.ground_queries, invalid_queries=self.invalid_queries,
                    cached_locations=len(self.cache))


@lru_cache(maxsize=1)
def _default_station_ground():
    return StationGround()


def validate_declared_station(station, ground=None):
    """Recheck new AGL records, leaving unmarked historical records unchanged."""
    if not isinstance(station, dict):
        raise ValueError('Station must be a mapping')
    if station.get('handover') is not None:
        validate_handover(station,ground=ground,check_ground=True)
        return True
    if not any(key in station for key in HEIGHT_FIELDS):
        return False
    checker = (ground if isinstance(ground, StationGround) else
               StationGround(ground) if ground is not None else _default_station_ground())
    checker.validate(station)
    return True

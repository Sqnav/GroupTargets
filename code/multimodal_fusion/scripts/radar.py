"""Bounded HDF5 hyperslab reads and mask-aware local four-dimensional evidence."""
from collections import OrderedDict
from itertools import product
import numpy as np
from .geometry import C,wrap_difference

FEATURES=[('local_max_power','linear power'),('local_mean_power','linear power'),('local_energy_sum','power-bin sum'),
    ('background_median_power','linear power'),('peak_contrast_db','dB'),('valid_bin_fraction','1'),
    ('peak_power_fraction','1'),('normalized_entropy','1'),
    ('centroid_offset_range_bins','bin'),('centroid_offset_doppler_bins','bin'),('centroid_offset_u_bins','bin'),('centroid_offset_v_bins','bin'),
    ('std_range_bins','bin'),('std_doppler_bins','bin'),('std_u_bins','bin'),('std_v_bins','bin'),
    ('peak_offset_range_m','m'),('peak_offset_doppler_hz','Hz'),('peak_offset_u','1'),('peak_offset_v','1'),
    ('interpolated_power','linear power'),('interpolation_valid_weight','1'),('core_bin_count','bin'),('background_bin_count','bin')]


class RadarVolume:
    def __init__(self,path,config):
        import h5py
        self.path=path;self.config=config;self.handle=h5py.File(path,'r',rdcc_nbytes=16*1024*1024)
        try:self._validate()
        except BaseException:self.handle.close();raise
        self.cache=OrderedDict();self.read_elements=0;self.cache_hits=0

    def _validate(self):
        h=self.handle
        if h.attrs.get('schema')!='radar_joint_power_v2':raise ValueError('Expected native radar_joint_power_v2 HDF5')
        self.joint=h['joint_power']
        if self.joint.shape!=(128,40,16,16) or self.joint.dtype.kind!='f':raise ValueError('Expected joint power [128,40,16,16]')
        if self.joint.attrs.get('axes')!='range,doppler,u,v':raise ValueError('Joint power axis order differs')
        self.axes=[np.asarray(h[k],float) for k in ('range_axis','doppler_axis','u_axis','v_axis')]
        self.steps=[];self.periods=[]
        for a,n in zip(self.axes,self.joint.shape):
            if a.shape!=(n,) or not np.isfinite(a).all() or not np.all(np.diff(a)>0):raise ValueError('Invalid physical coordinate axis')
            delta=float(a[1]-a[0])
            if not np.allclose(np.diff(a),delta,rtol=1e-8,atol=1e-10):raise ValueError('Uniform native FFT axes required')
            self.steps.append(delta);self.periods.append(n*delta)
        for name in ('carrier_hz','bandwidth_hz','pulse_interval_s'):
            if not np.isfinite(h.attrs[name]) or h.attrs[name]<=0:raise ValueError('Invalid radar configuration '+name)
        if not np.isclose(self.steps[0],C/(2*h.attrs['bandwidth_hz']),rtol=1e-8):raise ValueError('Range scale differs from bandwidth')
        if not np.isclose(self.periods[1],1/h.attrs['pulse_interval_s'],rtol=1e-8):raise ValueError('Doppler scale differs from PRI')
        if not np.allclose(self.axes[0],np.arange(128)*self.steps[0],rtol=0,atol=1e-8):raise ValueError('Range axis is not the native IFFT grid')
        if not np.allclose(self.axes[1],np.fft.fftshift(np.fft.fftfreq(40,d=h.attrs['pulse_interval_s'])),rtol=0,atol=1e-8):raise ValueError('Doppler axis is not the native FFT grid')
        wavelength=C/float(h.attrs['carrier_hz'])
        for dimension,name in ((2,'spacing_y_m'),(3,'spacing_z_m')):
            spacing=float(h[name][()])
            if not np.isfinite(spacing) or spacing<=0:raise ValueError('Invalid array spacing')
            expected=np.fft.fftshift(np.fft.fftfreq(16,d=spacing/wavelength))
            if not np.allclose(self.axes[dimension],expected,rtol=1e-8,atol=1e-10):raise ValueError('Spatial frequency scale differs from array spacing')
        self.ae=np.asarray(h['ae_valid'],bool);self.rd=np.asarray(h['rd_valid'],bool) if 'rd_valid' in h else np.ones((128,40),bool)
        if self.ae.shape!=(16,16) or self.rd.shape!=(128,40):raise ValueError('Invalid validity-mask shapes')
        u,v=np.meshgrid(self.axes[2],self.axes[3],indexing='ij')
        if np.any(self.ae&(u*u+v*v>1+1e-10)):raise ValueError('AE mask includes nonphysical directions')
        self.attrs=dict(h.attrs);self.velocity_axis_verified=bool(h.attrs.get('physical_velocity_axis_verified',False))
        self.wavelength=C/float(h.attrs['carrier_hz'])

    def close(self):self.handle.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    def nearest(self,value,dimension):
        a=self.axes[dimension]
        distance=np.abs(a-value) if dimension==0 else np.abs(wrap_difference(a,value,self.periods[dimension]))
        return int(np.argmin(distance))

    def _slab(self,indices):
        r,d,u,v=indices;lo,hi=int(r.min()),int(r.max())+1;dl,dh=int(d.min()),int(d.max())+1
        key=(lo,hi,dl,dh)
        if key in self.cache:
            self.cache_hits+=1;slab=self.cache.pop(key);self.cache[key]=slab
        else:
            # Full spatial chunks are small; never read the whole range volume.
            slab=np.asarray(self.joint[lo:hi,dl:dh,:,:])
            if not np.isfinite(slab).all() or np.any(slab<0):raise ValueError('Invalid linear joint power')
            self.read_elements+=slab.size;self.cache[key]=slab
            while len(self.cache)>self.config['slab_cache_entries']:self.cache.popitem(last=False)
        data=np.take(np.take(np.take(np.take(slab,r-lo,axis=0),d-dl,axis=1),u,axis=2),v,axis=3)
        valid=self.rd[r[:,None],d[None,:]][:,:,None,None]&self.ae[u[:,None],v[None,:]][None,None,:,:]
        return data,valid

    def window(self,q,half,full_doppler):
        indices=[]
        for dimension,(value,width,n) in enumerate(zip(q,half,self.joint.shape)):
            if dimension==1 and full_doppler:indices.append(np.arange(n));continue
            center=self.nearest(value,dimension)
            index=np.arange(center-width,center+width+1)
            indices.append(index[(index>=0)&(index<n)] if dimension==0 else index%n)
        power,valid=self._slab(indices)
        return indices,power,valid

    def interpolate(self,q):
        choices=[]
        for dimension,(value,a) in enumerate(zip(q,self.axes)):
            if dimension==0 and not a[0]<=value<=a[-1]:return None,0.
            fraction=(value-a[0])/self.steps[dimension]
            if dimension:fraction%=len(a)
            low=int(np.floor(fraction));weight=fraction-low
            high=min(low+1,len(a)-1) if dimension==0 else (low+1)%len(a)
            choices.append([(low,1-weight),(high,weight)])
        indices=[np.unique([c[0] for c in pair]) for pair in choices];power,valid=self._slab(indices)
        maps=[{int(index):i for i,index in enumerate(a)} for a in indices];total=coverage=0.
        for corner in product(*choices):
            weight=float(np.prod([c[1] for c in corner]))
            if weight<=1e-15:continue
            index=tuple(maps[j][c[0]] for j,c in enumerate(corner))
            if valid[index]:coverage+=weight;total+=weight*float(power[index])
        return (total if coverage>=1-1e-9 else None),coverage

    def query(self,candidate):
        q=candidate['query'];features=np.full(len(FEATURES),np.nan);profile=np.full(40,np.nan);peak=np.full(4,np.nan)
        reasons=list(candidate['reasons']);geometry_valid=candidate['geometry_valid']
        if geometry_valid and (not np.isfinite(q[[0,2,3]]).all() or q[2]*q[2]+q[3]*q[3]>1+1e-10):reasons.append('outside_direction_cosine_disk');geometry_valid=False
        if geometry_valid and not self.axes[0][0]<=q[0]<=self.axes[0][-1]:reasons.append('outside_sampled_range');geometry_valid=False
        prior_available=bool(candidate['velocity_prior_available']);in_band=bool(prior_available and self.axes[1][0]<=q[1]<self.axes[1][0]+self.periods[1])
        prior_used=bool(in_band and (self.velocity_axis_verified or self.config['allow_unverified_doppler_prior']))
        mode='visual_velocity_prior' if prior_used else 'full_doppler_axis'
        fallback=None if prior_used else ('velocity_unavailable' if not prior_available else 'doppler_prior_outside_unambiguous_band' if not in_band else 'physical_velocity_axis_unverified')
        metadata=dict(geometry_valid=geometry_valid,valid=False,reasons=reasons,doppler_prior_available=prior_available,
            doppler_prior_used=prior_used,doppler_search_mode=mode,doppler_fallback_reason=fallback,
            physical_velocity_axis_verified=self.velocity_axis_verified,peak_valid=False,
            interpolation_status=('verified_velocity_conditioned' if self.velocity_axis_verified and in_band else
                'disabled_physical_velocity_axis_unverified' if not self.velocity_axis_verified else
                'disabled_velocity_unavailable_or_outside_band'),
            interpolation_requires_verified_physical_doppler=True,
            doppler_hypothesis_status='verified_physical_axis' if self.velocity_axis_verified else
                'unverified_velocity_hypothesis_only; offsets are not certified physical velocity evidence')
        if not geometry_valid:return features,profile,peak,metadata
        half=self.config['local_half_width_bins'];outer=self.config['background_half_width_bins']
        indices,power,valid=self.window(q,outer,not prior_used)
        core_indices=[]
        for dimension,(value,width,n) in enumerate(zip(q,half,self.joint.shape)):
            if dimension==1 and not prior_used:core_indices.append(np.arange(n));continue
            center=self.nearest(value,dimension);values=np.arange(center-width,center+width+1)
            core_indices.append(values[(values>=0)&(values<n)] if dimension==0 else values%n)
        core_region=np.ones(power.shape,bool)
        for dimension in range(4):
            shape=[1]*4;shape[dimension]=len(indices[dimension]);core_region&=np.isin(indices[dimension],core_indices[dimension]).reshape(shape)
        mask=valid&core_region;background=valid&~core_region;values=power[mask].astype(float)
        count=int(mask.sum());features[5]=count/max(int(core_region.sum()),1);features[22]=count;features[23]=int(background.sum())
        metadata['window_indices']=[a.tolist() for a in core_indices]
        metadata['window_key']=':'.join(','.join(map(str,a)) for a in core_indices)
        if not count:metadata['reasons'].append('no_valid_neighborhood');return features,profile,peak,metadata
        metadata['valid']=True;features[:3]=[values.max(),values.mean(),values.sum()]
        if background.any():features[3]=float(np.median(power[background]))
        if features[0]>0 and np.isfinite(features[3]):
            floor=self.config['contrast_floor_power'];features[4]=10*np.log10((features[0]+floor)/(features[3]+floor))
        for j,index in enumerate(indices[1]):
            keep=mask[:,j,:,:]
            if keep.any():profile[index]=float(power[:,j,:,:][keep].mean())
        if self.velocity_axis_verified and prior_available and in_band:
            interpolated,coverage=self.interpolate(q);features[20]=np.nan if interpolated is None else interpolated;features[21]=coverage
        total=features[2]
        if total>0:
            flat=np.argmax(np.where(mask,power,-1));index=np.unravel_index(flat,power.shape)
            peak=np.asarray([self.axes[j][indices[j][index[j]]] for j in range(4)]);metadata['peak_valid']=True
            features[6]=features[0]/total;weights=values/total
            entropy=-float(np.sum(weights[weights>0]*np.log(weights[weights>0])))
            features[7]=entropy/np.log(count) if count>1 else 0.
            offsets=[]
            for dimension in range(4):
                coordinate=self.axes[dimension][indices[dimension]]
                center=q[dimension] if np.isfinite(q[dimension]) else peak[dimension]
                delta=coordinate-center if dimension==0 else wrap_difference(coordinate,center,self.periods[dimension])
                offsets.append(delta/self.steps[dimension])
                offset=peak[dimension]-q[dimension] if dimension==0 else (wrap_difference(peak[dimension],q[dimension],self.periods[dimension]) if np.isfinite(q[dimension]) else np.nan)
                features[16+dimension]=offset
            grids=np.meshgrid(*offsets,indexing='ij')
            for dimension,grid in enumerate(grids):
                z=grid[mask];mean=float(weights@z);features[12+dimension]=np.sqrt(max(float(weights@((z-mean)**2)),0.))
                if np.isfinite(q[dimension]):features[8+dimension]=mean
                if dimension==1 and not prior_used:
                    # A full FFT period has no privileged seam; use circular moments.
                    angles=2*np.pi*z/len(self.axes[1]);moment=weights@np.exp(1j*angles)
                    resultant=float(np.clip(abs(moment),0.,1.));metadata['doppler_shape_resultant']=resultant
                    features[9]=np.nan;features[13]=np.nan
                    if resultant>1e-12:
                        features[13]=np.sqrt(-2*np.log(resultant))*len(self.axes[1])/(2*np.pi)
                        if np.isfinite(q[1]):features[9]=np.angle(moment)*len(self.axes[1])/(2*np.pi)
        return features,profile,peak,metadata

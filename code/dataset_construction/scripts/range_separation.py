"""Dataset quality gate: two range peaks at every frame from one fixed site.

Truth is used only to qualify simulated datasets and reject sidelobes. This does
not supply target counts/coordinates to the downstream IQ-only estimators.
"""
import itertools
import math
import numpy as np
from scipy.signal import find_peaks

C=299792458.


def policy(config):
    p=config.get("range_separation",{})
    if not p.get("enabled",False):return None
    p=dict(dict(min_peak_separation_bins=1.5,min_valley_db=3.,peak_drop_db=12.,
           min_snr_db=14.,truth_gate_bins=1.,search_azimuth_step_deg=10.,
           search_margins_m=[150.,300.,600.,900.],search_group_height_offsets_m=[],
           range_oversampling=4,local_refinement_trials=1500,search_heading_offsets_deg=[0.]),**p)
    for key in ("min_peak_separation_bins","min_valley_db","peak_drop_db","min_snr_db",
                "truth_gate_bins","search_azimuth_step_deg"):
        if not np.isfinite(p[key]) or p[key]<=0:raise ValueError(f"Invalid range_separation.{key}")
    if p["min_peak_separation_bins"]<1.5 or p["truth_gate_bins"]>1:
        raise ValueError("Hann range gate requires >=1.5 native bins and truth gate <= one bin")
    if type(p["range_oversampling"]) is not int or not 1<=p["range_oversampling"]<=8:
        raise ValueError("Range oversampling must be an integer in 1..8")
    if type(p["local_refinement_trials"]) is not int or not 0<=p["local_refinement_trials"]<=10000:
        raise ValueError("Local refinement trials must be an integer in 0..10000")
    if not p["search_margins_m"] or any(not np.isfinite(v) or v<=0 for v in p["search_margins_m"]):
        raise ValueError("Station search margins must be positive")
    if any(not np.isfinite(v) for v in p["search_group_height_offsets_m"]):
        raise ValueError("Station search height offsets must be finite")
    if not p["search_heading_offsets_deg"] or any(not np.isfinite(v) for v in p["search_heading_offsets_deg"]):
        raise ValueError("Station search heading offsets must be finite")
    return p


def hann(n):
    return .5-.5*np.cos(2*np.pi*np.arange(n)/n)


def qualify(profile,ranges,config):
    """Require two truth-supported range peaks with a real intervening valley."""
    p=policy(config)
    if p is None:return dict(passed=True,enabled=False)
    fine=np.asarray(profile,float);factor=len(fine)//config["iq_shape"][1]
    if factor<1 or len(fine)!=factor*config["iq_shape"][1]:raise ValueError("Wrong range profile size")
    power=fine;dr=C/(2*config["bandwidth_hz"]);step=dr/factor
    floor=max(float(np.median(power)),float(power.max())*1e-14,np.finfo(float).tiny)
    threshold=max(floor*10**(p["min_snr_db"]/10),float(power.max())*10**(-p["peak_drop_db"]/10))
    peaks,_=find_peaks(power,height=threshold,distance=math.ceil(p["min_peak_separation_bins"]*factor))
    candidates=[]
    for k in peaks:
        matches=np.where(abs(np.asarray(ranges)-k*step)<=p["truth_gate_bins"]*dr)[0]
        if len(matches):candidates.append((int(k),matches))
    pairs=[];best_margin=-100.
    for (a,ia),(b,ib) in itertools.combinations(candidates,2):
        if b-a<p["min_peak_separation_bins"]*factor:continue
        if not any(i!=j for i in ia for j in ib):continue
        # Zero padding samples existing lobes more finely; the physical minimum
        # separation remains tied to c/(2B), never the interpolated grid spacing.
        valley=float(np.min(power[a+1:b]))
        depth=10*np.log10(min(power[a],power[b])/max(valley,np.finfo(float).tiny))
        best_margin=max(best_margin,float(depth-p["min_valley_db"]))
        if depth>=p["min_valley_db"]:
            pairs.append(dict(peak_bins=[a,b],peak_ranges_m=[a*step,b*step],
                              separation_m=(b-a)*step,valley_depth_db=float(depth),
                              supporting_target_indices=[ia.tolist(),ib.tolist()]))
    best=max(pairs,key=lambda pair:pair["valley_depth_db"],default=None)
    return dict(passed=best is not None,enabled=True,range_resolution_m=dr,range_grid_step_m=step,
                required_peak_separation_m=p["min_peak_separation_bins"]*dr,
                truth_range_span_m=float(np.ptp(ranges)),supported_peak_count=len(candidates),
                supported_peak_ranges_m=[a*step for a,_ in candidates],best_pair=best,
                valley_margin_db=best_margin)


def predicted_profiles(config,geo,radar):
    """Exact noiseless mean-channel range power via target Gram matrices.

    Equivalent to range Hann IFFT, pulse-Hann weighting, sum of Doppler powers;
    avoids materializing every candidate's full Q*K*Ny*Nz IQ cube.
    """
    q,k,ny,nz=config["iq_shape"];r=geo["ranges"];v=geo["radial"]
    direction=geo["local"]/r[...,None]
    amp=(config["reference_range_m"]/r)**2*np.sqrt(config["relative_rcs"])*np.exp(-4j*np.pi*r/radar.wavelength)
    f=(np.arange(k)-k//2)*config["bandwidth_hz"]/k
    wr=hann(k);wt=hann(q)**2
    nfft=k*(policy(config) or {}).get("range_oversampling",4)
    response=np.fft.ifft(np.exp(-4j*np.pi*r[...,None]*f/C)*wr,n=nfft,axis=-1)*nfft/wr.sum()
    delta_v=v[:,:,None]-v[:,None,:]
    gram=np.sum(np.exp(-4j*np.pi*delta_v[...,None]*np.arange(q)*radar.pulse_interval_s/radar.wavelength)*wt,axis=-1)/wt.sum()
    for axis,n in ((1,ny),(2,nz)):
        du=direction[:,:,None,axis]-direction[:,None,:,axis]
        gram*=np.mean(np.exp(1j*np.pi*du[...,None]*np.arange(n)),axis=-1)
    gram*=amp[:,:,None]*amp[:,None,:].conj()
    power=np.einsum('fir,fij,fjr->fr',response,gram,response.conj(),optimize=True).real
    return np.maximum(power,0.)


def measured_profile(iq,oversampling=4):
    q,k,_,_=iq.shape;wr=hann(k);wt=hann(q)**2
    result=np.zeros(k*oversampling)
    for start in range(0,q,4):
        x=np.fft.ifft(iq[start:start+4]*wr[None,:,None,None],n=k*oversampling,axis=1)*k*oversampling/wr.sum()
        result+=np.sum(np.mean(abs(x)**2,axis=(2,3))*wt[start:start+4,None],axis=0)/wt.sum()
    return result


def audit(config,geo,radar):
    profiles=predicted_profiles(config,geo,radar)
    rows=[dict(frame_idx=i,**qualify(p,r,config)) for i,(p,r) in enumerate(zip(profiles,geo["ranges"]))]
    failures=[r["frame_idx"] for r in rows if not r["passed"]]
    pairs=[r["best_pair"] for r in rows if r["passed"]]
    return dict(passed=not failures,frames=len(rows),failed_frames=failures,
                min_range_span_m=float(np.ptp(geo["ranges"],axis=1).min()),
                min_peak_separation_m=min((p["separation_m"] for p in pairs),default=None),
                min_valley_depth_db=min((p["valley_depth_db"] for p in pairs),default=None),
                worst_valley_margin_db=min(r["valley_margin_db"] for r in rows),rows=rows)


def choose_station(trajectory,config,station,radar,geometry):
    """Search fixed horizontal sites and fixed headings, never move per frame."""
    p=policy(config);points=trajectory["positions"].reshape(-1,3)
    if trajectory["positions"].shape[1]<2:raise ValueError("At least two targets required by range separation")
    center=(points[:,:2].min(axis=0)+points[:,:2].max(axis=0))/2
    radius=np.linalg.norm((points[:,:2].max(axis=0)-points[:,:2].min(axis=0))/2)
    candidates=[]
    heights=[float(station["auto_height_m"])]
    heights.extend(-(points[:,2].min()+points[:,2].max())/2+v for v in p["search_group_height_offsets_m"])
    for margin,height,heading_offset in itertools.product(p["search_margins_m"],heights,p["search_heading_offsets_deg"]):
        for angle in np.arange(0.,360.,p["search_azimuth_step_deg"]):
            rad=np.deg2rad(angle);xy=center+(radius+margin)*np.array([np.cos(rad),np.sin(rad)])
            proposed=dict(station,position_ned_m=[*map(float,xy),-float(height)],
                          heading_deg=float((angle+180+heading_offset)%360),
                          placement="fixed per episode; every-frame Hann range separation; no map LOS validation")
            local=dict(config,station=proposed)
            try:geo=geometry(trajectory,local,radar)
            except ValueError:continue
            span=float(np.ptp(geo["ranges"],axis=1).min())
            if span<p["min_peak_separation_bins"]*C/(2*config["bandwidth_hz"]):continue
            candidates.append((span,proposed,geo))
    candidates.sort(key=lambda x:-x[0])
    best_fail=None;best_station=None
    def selection(proposed,result,tested):
        proposed["range_separation_selection"]=dict(candidates_tested=tested,
            candidate_count=len(candidates),frames=result["frames"],
            min_range_span_m=result["min_range_span_m"],
            min_peak_separation_m=result["min_peak_separation_m"],
            min_valley_depth_db=result["min_valley_depth_db"])
        return proposed
    for index,(_,proposed,geo) in enumerate(candidates):
        indices=sorted({0,len(geo["ranges"])//2,len(geo["ranges"])-1})
        quick={key:geo[key][indices] for key in ("local","ranges","radial")}
        if not audit(dict(config,station=proposed),quick,radar)["passed"]:continue
        result=audit(dict(config,station=proposed),geo,radar)
        if best_fail is None or (len(result["failed_frames"]),-result["worst_valley_margin_db"])<(len(best_fail["failed_frames"]),-best_fail["worst_valley_margin_db"]):
            best_fail=result;best_station=proposed
        if result["passed"]:
            return selection(proposed,result,index+1)
    if best_station is not None:
        rng=np.random.default_rng(98173)
        for trial in range(p["local_refinement_trials"]):
            pos=np.array(best_station["position_ned_m"])+rng.uniform(-1,1,3)*[50.,50.,20.]
            proposed=dict(best_station,position_ned_m=pos.tolist(),
                          heading_deg=float(np.rad2deg(np.arctan2(center[1]-pos[1],center[0]-pos[0]))%360))
            try:geo=geometry(trajectory,dict(config,station=proposed),radar)
            except ValueError:continue
            indices=sorted(set([0,len(geo["ranges"])//2,len(geo["ranges"])-1,*best_fail["failed_frames"]]))
            quick={key:geo[key][indices] for key in ("local","ranges","radial")}
            if not audit(dict(config,station=proposed),quick,radar)["passed"]:continue
            result=audit(dict(config,station=proposed),geo,radar)
            if result["passed"]:return selection(proposed,result,len(candidates)+trial+1)
            if (len(result["failed_frames"]),-result["worst_valley_margin_db"])<(len(best_fail["failed_frames"]),-best_fail["worst_valley_margin_db"]):
                best_fail=result;best_station=proposed
    raise ValueError(f"{trajectory['name']}: no fixed site meets two-range-peak requirement on every frame; "
                     f"searched {len(candidates)} candidates; best failing frames="
                     f"{None if best_fail is None else best_fail['failed_frames']}. "
                     "Change trajectory/formation or explicit search settings; requirement was not relaxed.")

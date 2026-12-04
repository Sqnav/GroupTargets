"""Monostatic frequency-channel IQ -> anonymous range/azimuth/elevation peaks.

Only IQ and instrument settings enter the estimator. No target count or labels.
"""

import numpy as np

from scipy.ndimage import maximum_filter

from scipy.optimize import minimize

C = 299792458.0

ANGULAR_CANDIDATE_POLICY = "legacy_angular_peaks_then_periodic_rawfit_nms_v1"

DETECTOR_VERSION = "rectangular_fft_bartlett_v1"

LEGACY_DETECTOR_VERSION = "legacy_hann_fft_bartlett_v1"

def hann(n):
    return .5 - .5 * np.cos(2 * np.pi * np.arange(n) / n)

def window_policy(window_mode="rectangular"):
    """Declare every IQ axis; the historical taper requires an explicit opt-in."""
    if window_mode not in ("rectangular", "hann_legacy"):
        raise ValueError("window_mode must be rectangular or explicit hann_legacy")
    taper = "periodic_hann" if window_mode == "hann_legacy" else "rectangular"
    return dict(mode=window_mode, range_window=taper, doppler_window=taper,
                array_y_window=taper, array_z_window="rectangular")

def _spatial_window(ny, nz, window_mode):
    policy = window_policy(window_mode)
    # The historical detector tapered only y; z always kept its full aperture.
    wy = hann(ny) if policy["mode"] == "hann_legacy" else np.ones(ny)
    return wy[:, None] * np.ones((1, nz))

def subbin(values):
    a, b, c = np.log(np.maximum(values, np.finfo(float).tiny))
    d = a - 2*b + c
    return float(np.clip(.5*(a-c)/d, -.5, .5)) if d < -1e-12 else 0.

def peaks(power, threshold, mode="wrap"):
    mask = (power > threshold) & (power == maximum_filter(power, size=3, mode=mode))
    candidates = np.argwhere(mask)
    return sorted((tuple(p) for p in candidates), key=lambda p: -power[p])

def transform(iq, instrument, *, window_mode="rectangular"):
    policy = window_policy(window_mode)
    x = np.asarray(iq)
    if (x.ndim != 4 or min(x.shape) < 4 or not np.iscomplexobj(x)
            or not np.isfinite(x).all()):
        raise ValueError("Expected finite complex IQ with axes (pulse,subcarrier,y,z), sizes >=4")
    for key in ("carrier_hz", "bandwidth_hz", "pulse_interval_s"):
        if not np.isfinite(instrument[key]) or instrument[key] <= 0:
            raise ValueError(f"Invalid {key}")
    q,k,ny,nz = x.shape
    wr,wt = (hann(k),hann(q)) if policy["mode"] == "hann_legacy" else (np.ones(k),np.ones(q))
    requirement=instrument.get("range_separation",{})
    factor=requirement.get("range_oversampling",1) if requirement.get("enabled") else 1
    if type(factor) is not int or not 1<=factor<=8:raise ValueError("Invalid range FFT oversampling")
    weighted=x*wr[None,:,None,None]
    nfft=k*factor
    if factor>1:
        left=nfft//2-k//2
        weighted=np.pad(weighted,((0,0),(left,nfft-k-left),(0,0),(0,0)))
    profiles = np.fft.ifft(np.fft.ifftshift(weighted,axes=1),axis=1)*nfft/wr.sum()
    rd = np.fft.fft(profiles*wt[:,None,None,None],axis=0)/wt.sum()
    power = np.mean(np.abs(rd)**2,axis=(2,3))
    return rd,power

def range_grid_step(instrument):
    requirement=instrument.get("range_separation",{})
    factor=requirement.get("range_oversampling",1) if requirement.get("enabled") else 1
    return C/(2*instrument["bandwidth_hz"]*factor)

def periodic_boundary_nms(candidates, ny, nz):
    """Remove wrapped angular duplicates within one RD snapshot only.

    The existing nonwrapped peak selection stays intact. A half-wavelength
    array has period two in each direction cosine, so opposite FFT edges can
    describe the same unresolved main-lobe neighborhood. Among those existing
    candidates the unwindowed, all-element complex least-squares fit chooses a
    representative. Its residual is never used as an absolute rejection gate:
    real unresolved mixtures can have a large single-steering residual too.

    Greedy suppression avoids merging an entire chain of distinct peaks. The
    alternatives remain explicit ambiguity evidence, not extra UAV detections.
    """
    if not candidates:
        return [], 0
    if len({tuple(candidate["rd_bin"]) for candidate in candidates}) != 1:
        raise ValueError("Periodic angular NMS must operate on one RD snapshot")
    thresholds = np.array([2/ny, 2/nz], float)
    directions = np.asarray([c["direction_cosines_array"][1:] for c in candidates])
    pending = set(range(len(candidates)))
    retained = set()
    suppressed_count = 0
    order = sorted(pending, key=lambda i: (candidates[i]["spatial_residual_fraction"],
                                          -candidates[i]["power"], i))
    for index in order:
        if index not in pending:
            continue
        pending.remove(index)
        retained.add(index)
        alternatives = []
        for other in sorted(pending):
            absolute = np.abs(directions[other]-directions[index])
            periodic = np.abs((directions[other]-directions[index]+1) % 2-1)
            # Ordinary neighbors were already handled by the original NMS.
            if not (np.all(periodic < thresholds) and not np.all(absolute < thresholds)):
                continue
            candidate = candidates[other]
            alternatives.append(dict(
                direction_cosines_array=list(candidate["direction_cosines_array"]),
                azimuth_deg=candidate["azimuth_deg"], elevation_deg=candidate["elevation_deg"],
                power=candidate["power"], spatial_residual_fraction=candidate["spatial_residual_fraction"],
                angle_boundary_constrained=candidate["angle_boundary_constrained"],
                periodic_direction_cosine_gap=periodic.tolist()))
            pending.remove(other)
        representative = candidates[index]
        representative["periodic_nms_group_size"] = 1+len(alternatives)
        representative["angle_periodic_ambiguity"] = bool(alternatives or representative["angle_boundary_constrained"])
        if alternatives:
            representative["periodic_nms_alternatives"] = alternatives
            representative["periodic_nms_representative_selection"] = "minimum_unwindowed_single_steering_residual"
            representative["periodic_nms_interpretation"] = (
                "One FFT angular neighborhood; unwindowed array fit selects a representative, "
                "not proof of a unique target or a resolved endfire ambiguity")
        suppressed_count += len(alternatives)
    return [candidate for i, candidate in enumerate(candidates) if i in retained], suppressed_count

def detect(rd, power, instrument, options, *, window_mode="rectangular"):
    policy = window_policy(window_mode)
    detector_version = LEGACY_DETECTOR_VERSION if policy["mode"] == "hann_legacy" else DETECTOR_VERSION
    q,k,ny,nz = rd.shape
    wavelength = C/instrument["carrier_hz"]
    dr = range_grid_step(instrument)
    dv = wavelength/(2*q*instrument["pulse_interval_s"])
    largest = float(power.max())
    if largest <= 0:
        return [],dict(noise_floor=0.,threshold=0.,truncated=False,rd_peak_count=0,
                       detector_version=detector_version,window_policy=policy,
                       angular_candidate_policy=ANGULAR_CANDIDATE_POLICY,
                       angular_periodic_suppressed_count=0,angular_periodic_group_count=0,
                       angular_boundary_candidate_count=0,
                       angular_boundary_count_scope="before_periodic_boundary_nms")
    floor = max(float(np.median(power)),largest*1e-14,np.finfo(float).tiny)
    threshold = max(floor*10**(options["min_snr_db"]/10),largest*10**(-options["rd_peak_drop_db"]/10))
    oversampling = options["spatial_oversampling"]
    my,mz = ny*oversampling,nz*oversampling
    uy,uz = np.fft.fftfreq(my,d=.5),np.fft.fftfreq(mz,d=.5)
    valid = uy[:,None]**2+uz[None,:]**2 < 1-1e-6
    window = _spatial_window(ny,nz,window_mode)
    iy,iz = np.arange(ny)[:,None],np.arange(nz)[None,:]
    angle_floor = floor*np.sum(window**2)/window.sum()**2
    candidates=[]
    periodic_suppressed = periodic_groups = boundary_candidates = 0
    rd_peaks = peaks(power,threshold)
    limit=options["max_candidates"]
    for j,h in rd_peaks[:4*limit]:
        delta_r = subbin([power[j,(h-1)%k],power[j,h],power[j,(h+1)%k]])
        delta_v = subbin([power[(j-1)%q,h],power[j,h],power[(j+1)%q,h]])
        distance = ((h+delta_r)%k)*dr
        velocity = -((j+delta_v+q/2)%q-q/2)*dv
        snapshot=rd[j,h]
        beam=np.fft.fft2(snapshot*window,s=(my,mz))/window.sum()
        bp=np.where(valid,np.abs(beam)**2,-np.inf)
        angular_threshold=max(angle_floor*10**(options["min_snr_db"]/10),float(bp.max())*10**(-options["angle_peak_drop_db"]/10))
        accepted=[]
        rd_candidates=[]
        for a,b in peaks(bp,angular_threshold):
            y,z=float(uy[a]),float(uz[b])
            if any(abs(y-y0)<2/ny and abs(z-z0)<2/nz for y0,z0 in accepted):
                continue
            def objective(u):
                steering=np.exp(-1j*np.pi*(iy*u[0]+iz*u[1]))
                return -float(abs(np.sum(snapshot*window*steering)/window.sum())**2)/max(float(bp[a,b]),1e-30)
            bounds=[(max(-.999,y-4/my),min(.999,y+4/my)),
                    (max(-.999,z-4/mz),min(.999,z+4/mz))]
            fit=minimize(objective,[y,z],method="SLSQP",bounds=bounds,
                         constraints=[dict(type="ineq",fun=lambda u:.999999-np.dot(u,u))],
                         options=dict(maxiter=40,ftol=1e-9))
            refined=bool(fit.success and np.dot(fit.x,fit.x)<1)
            if refined: y,z=map(float,fit.x)
            if any(abs(y-y0)<2/ny and abs(z-z0)<2/nz for y0,z0 in accepted):
                continue
            accepted.append((y,z))
            ux=np.sqrt(max(1-y*y-z*z,1e-12))
            steering=np.exp(1j*np.pi*(iy*y+iz*z))
            amplitude=np.vdot(steering,snapshot)/(ny*nz)
            residual=float(np.sum(abs(snapshot-amplitude*steering)**2)/max(np.sum(abs(snapshot)**2),1e-30))
            rd_candidates.append(dict(range_m=float(distance),azimuth_deg=float(np.rad2deg(np.arctan2(y,ux))),
                elevation_deg=float(np.rad2deg(np.arcsin(z))),radial_velocity_m_s=float(velocity),
                doppler_hz=float(-2*velocity/wavelength),position_array_m=(distance*np.array([ux,y,z])).tolist(),
                power=float(bp[a,b]),snr_proxy_db=float(10*np.log10(bp[a,b]/angle_floor)),
                spatial_residual_fraction=residual,angle_refined=refined,rd_bin=[int(j),int(h)],
                direction_cosines_array=[float(ux),float(y),float(z)],
                angle_boundary_constrained=bool(1-y*y-z*z <= 1e-5),
                confirmed_individual=False,interpretation="resolved spectral candidate; may represent multiple targets"))
        boundary_candidates += sum(c["angle_boundary_constrained"] for c in rd_candidates)
        rd_candidates, suppressed = periodic_boundary_nms(rd_candidates, ny, nz)
        periodic_suppressed += suppressed
        periodic_groups += sum(c["periodic_nms_group_size"] > 1 for c in rd_candidates)
        candidates.extend(rd_candidates)
    candidates.sort(key=lambda d:-d["power"])
    return candidates[:limit],dict(noise_floor=floor,threshold=threshold,
        detector_version=detector_version,window_policy=policy,
        truncated=len(candidates)>limit or len(rd_peaks)>4*limit,rd_peak_count=len(rd_peaks),
        angular_candidate_policy=ANGULAR_CANDIDATE_POLICY,
        angular_periodic_suppressed_count=periodic_suppressed,
        angular_periodic_group_count=periodic_groups,
        angular_boundary_candidate_count=boundary_candidates,
        angular_boundary_count_scope="before_periodic_boundary_nms")

def to_world(detections,station,basis):
    station=np.asarray(station,float);basis=np.asarray(basis,float)
    if station.shape!=(3,) or basis.shape!=(3,3) or not np.isfinite(station).all() or not np.isfinite(basis).all():
        raise ValueError("Invalid station/basis")
    if not np.allclose(basis.T@basis,np.eye(3),atol=1e-6):
        raise ValueError("Array basis must be orthonormal")
    for i,d in enumerate(detections,1):
        position=station+np.asarray(d["position_array_m"])@basis.T
        d.update(candidate_id=i,position_ned_m=position.tolist(),height_above_ned_origin_m=float(-position[2]))
    return detections

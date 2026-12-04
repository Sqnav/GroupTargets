"""Fast range screening and a versioned partial-range peak acceptance wrapper.

The complex128 Gram/periodic-Hann model is identical to range_separation;
batched matrix multiplication changes only the contraction/reduction order.
Numerically ambiguous frames use the original predictor. Callers must still
run the original all-frame predictor with the same versioned acceptance rule
before committing a fixed station. Unmarked legacy configurations keep the
original gate and labels exactly.
"""
import itertools
import math
import hashlib
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

import range_separation as reference

PARTIAL_PEAK_RULE = 'partial_range_peaks_v1'


def gate_source_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def partial_peak_rule(config):
    p=reference.policy(config)
    if p is None:return False
    rule=p.get('peak_count_rule')
    if rule is None:return False
    if rule!=PARTIAL_PEAK_RULE:raise ValueError('Unknown distance-peak count rule')
    if p.get('gate_source_sha256')!=gate_source_sha256():
        raise ValueError('Partial-range gate implementation changed; preserve existing IQ/configuration')
    return True


def diagnose_profile(profile,ranges,config):
    """Explain the frozen gate without turning mixture peaks into individual IDs.

    Effective K is the longest ordered chain of supported peaks whose adjacent
    pairs satisfy the physical spacing and weaker-peak valley gates. Supporting
    member sets may overlap and contain multiple members; no one-to-one matching
    or independent localization is required.
    """
    result=reference.qualify(profile,ranges,config)
    p=reference.policy(config)
    if p is None:return result
    power=np.asarray(profile,float);ranges=np.asarray(ranges,float)
    dr=reference.C/(2*config['bandwidth_hz']);factor=len(power)//config['iq_shape'][1];step=dr/factor
    floor=max(float(np.median(power)),float(power.max())*1e-14,np.finfo(float).tiny)
    threshold=max(floor*10**(p['min_snr_db']/10),float(power.max())*10**(-p['peak_drop_db']/10))
    required=p['min_peak_separation_bins']*dr
    raw=find_peaks(power)[0]
    height=find_peaks(power,height=threshold)[0]
    spaced=find_peaks(power,height=threshold,distance=math.ceil(p['min_peak_separation_bins']*factor))[0]
    def supported(peaks):
        return [(int(k),np.flatnonzero(abs(ranges-k*step)<=p['truth_gate_bins']*dr)) for k in peaks
                if np.any(abs(ranges-k*step)<=p['truth_gate_bins']*dr)]
    candidates=supported(spaced);raw_supported=supported(raw);height_supported=supported(height)
    chain=[1]*len(candidates);edges=[]
    for j,(b,ib) in enumerate(candidates):
        for i,(a,ia) in enumerate(candidates[:j]):
            if (b-a)*step+1e-10<required or not any(x!=y for x in ia for y in ib):continue
            valley=float(power[a+1:b].min())
            depth=float(10*np.log10(min(power[a],power[b])/max(valley,np.finfo(float).tiny)))
            edges.append((i,j,depth))
            if depth>=p['min_valley_db']:chain[j]=max(chain[j],chain[i]+1)
    count=max(chain,default=0)
    weak_margin=-100.;separation_margin=-required
    for (a,ia),(b,ib) in itertools.combinations(raw_supported,2):
        if (b-a)*step+1e-10>=required and any(x!=y for x in ia for y in ib):
            weak_margin=max(weak_margin,float(10*np.log10(max(min(power[a],power[b]),np.finfo(float).tiny)/threshold)))
    for (a,ia),(b,ib) in itertools.combinations(height_supported,2):
        if any(x!=y for x in ia for y in ib):separation_margin=max(separation_margin,(b-a)*step-required)
    reason='passed'
    if not result['passed']:
        if len(height)<2:reason='weak_second_peak' if len(raw_supported)>=2 else 'one_main_peak'
        elif len(spaced)<2:reason='insufficient_peak_separation'
        elif not edges:reason='truth_support_failed'
        else:reason='insufficient_valley_depth'
    return dict(result,effective_peak_count=count,member_count=len(ranges),failure_reason=reason,
        height_peak_count=len(height),spaced_peak_count=len(spaced),
        peak_support_member_sets=[indices.tolist() for _,indices in candidates],
        separation_margin_m=float(separation_margin),weak_peak_margin_db=float(weak_margin),
        quality_margin=float(min(result['valley_margin_db'],separation_margin/dr,weak_margin/3.)),
        valley_reference='weaker_of_the_two_peaks')


def qualify(profile,ranges,config):
    if not partial_peak_rule(config):return reference.qualify(profile,ranges,config)
    result=diagnose_profile(profile,ranges,config)
    count=result['effective_peak_count'];members=result['member_count']
    if count>=members:
        result.update(passed=False,failure_reason='all_members_range_resolved',quality_margin=-100.)
    result.update(peak_count_rule=PARTIAL_PEAK_RULE,required_peak_count_min=2,
                  required_peak_count_max_exclusive=members)
    return result


def summarize_rows(rows,ranges):
    failures=[row['frame_idx'] for row in rows if not row['passed']]
    pairs=[row['best_pair'] for row in rows if row['passed']]
    result=dict(passed=not failures,frames=len(rows),failed_frames=failures,
        min_range_span_m=float(np.ptp(ranges,axis=1).min()),
        min_peak_separation_m=min((p['separation_m'] for p in pairs),default=None),
        min_valley_depth_db=min((p['valley_depth_db'] for p in pairs),default=None),
        worst_valley_margin_db=min(row['valley_margin_db'] for row in rows),rows=rows)
    if rows and 'failure_reason' in rows[0]:
        result.update(failure_counts=dict(Counter(row['failure_reason'] for row in rows if not row['passed'])),
            temporally_intermittent=0<len(failures)<len(rows),
            worst_quality_margin=min(row['quality_margin'] for row in rows),
            worst_separation_margin_m=min(row['separation_margin_m'] for row in rows),
            worst_weak_peak_margin_db=min(row['weak_peak_margin_db'] for row in rows),
            effective_peak_count_min=min(row['effective_peak_count'] for row in rows),
            effective_peak_count_max=max(row['effective_peak_count'] for row in rows))
    return result


def audit(config,geo,radar):
    if not partial_peak_rule(config):return reference.audit(config,geo,radar)
    profiles=reference.predicted_profiles(config,geo,radar)
    rows=[dict(frame_idx=i,**qualify(power,ranges,config))
          for i,(power,ranges) in enumerate(zip(profiles,geo['ranges']))]
    return summarize_rows(rows,geo['ranges'])


@contextmanager
def range_gate_context():
    """Dispatch by each episode's frozen policy; legacy labels remain identical."""
    import generate_echoes as generator
    old_qualify,old_audit=generator.qualify,generator.range_audit
    generator.qualify,generator.range_audit=qualify,audit
    try:yield
    finally:generator.qualify,generator.range_audit=old_qualify,old_audit


def resolve_config(config,trajectories):
    import generate_echoes as generator
    partial_peak_rule(config)
    with range_gate_context():return generator.resolve_config(config,trajectories)


def frame_signal(*args,**kwargs):
    import generate_echoes as generator
    with range_gate_context():return generator.frame_signal(*args,**kwargs)


class PlanningRangeScreen:
    def __init__(self, config, radar):
        self.config, self.radar = config, radar
        partial_peak_rule(config)
        self.p = reference.policy(config)
        self.q, self.k, self.ny, self.nz = config['iq_shape']
        self.f = (np.arange(self.k) - self.k // 2) * config['bandwidth_hz'] / self.k
        self.wr = reference.hann(self.k)
        self.wt = reference.hann(self.q) ** 2
        self.pulse_indices = np.arange(self.q)
        self.array_indices = {n: np.arange(n) for n in (self.ny, self.nz)}
        self.nfft = self.k * (self.p or {}).get('range_oversampling', 4)
        self.calls = self.frames = self.fallback_frames = 0

    def profiles(self, geo):
        config, radar = self.config, self.radar
        r, v = geo['ranges'], geo['radial']
        direction = geo['local'] / r[..., None]
        amp = ((config['reference_range_m'] / r) ** 2 * np.sqrt(config['relative_rcs'])
               * np.exp(-4j * np.pi * r / radar.wavelength))
        response = np.fft.ifft(np.exp(-4j * np.pi * r[..., None] * self.f / reference.C)
                               * self.wr, n=self.nfft, axis=-1) * self.nfft / self.wr.sum()
        delta_v = v[:, :, None] - v[:, None, :]
        gram = np.sum(np.exp(-4j * np.pi * delta_v[..., None] * self.pulse_indices
                            * radar.pulse_interval_s / radar.wavelength) * self.wt,
                      axis=-1) / self.wt.sum()
        for axis, n in ((1, self.ny), (2, self.nz)):
            du = direction[:, :, None, axis] - direction[:, None, :, axis]
            gram *= np.mean(np.exp(1j * np.pi * du[..., None] * self.array_indices[n]), axis=-1)
        gram *= amp[:, :, None] * amp[:, None, :].conj()
        power = np.sum(np.matmul(gram.transpose(0, 2, 1), response) * response.conj(),
                       axis=1).real
        # A deliberately conservative envelope for complex128 contraction
        # roundoff, including cancellation. Unlike max(power)*epsilon it remains
        # nonzero when coherent targets nearly cancel. This is a numerical
        # screening guard, not a change to any physical quality threshold.
        n = r.shape[1]
        uncertainty = (4096 * np.finfo(float).eps * n * n
                       * np.max(np.abs(gram), axis=(1, 2))
                       * np.max(np.abs(response), axis=(1, 2)) ** 2)
        return np.maximum(power, 0.), uncertainty

    def _ambiguous(self, power, ranges, error):
        """Guard every power-dependent discrete decision used by qualify()."""
        p = self.p
        if p is None:
            return False
        if not np.isfinite(power).all() or not np.isfinite(error):
            return True
        error = max(float(error), np.finfo(float).tiny)
        snr = 10 ** (p['min_snr_db'] / 10)
        drop = 10 ** (-p['peak_drop_db'] / 10)
        floor = max(float(np.median(power)), float(power.max()) * 1e-14,
                    np.finfo(float).tiny)
        threshold = max(floor * snr, float(power.max()) * drop)
        threshold_error = error * max(snr, drop)
        middle = power[1:-1]
        potential = ((middle >= threshold - threshold_error - error)
                     & (middle >= power[:-2] - 2 * error)
                     & (middle >= power[2:] - 2 * error))
        # A near-threshold maximum, plateau, or neighbor tie can change either
        # peak presence or its index. Ignore irrelevant low-power background.
        if np.any(potential & ((np.abs(middle - threshold) <= threshold_error + error)
                               | (np.abs(middle - power[:-2]) <= 2 * error)
                               | (np.abs(middle - power[2:]) <= 2 * error))):
            return True
        factor = len(power) // self.k
        minimum_distance = math.ceil(p['min_peak_separation_bins'] * factor)
        unfiltered, _ = find_peaks(power, height=threshold)
        # scipy's distance pruning prioritizes peak height. Preserve original
        # tie-breaking if two competing peaks are within numerical uncertainty.
        for a, b in itertools.combinations(unfiltered, 2):
            if b - a < minimum_distance and abs(power[a] - power[b]) <= 2 * error:
                return True
        peaks, _ = find_peaks(power, height=threshold, distance=minimum_distance)
        dr = reference.C / (2 * self.config['bandwidth_hz'])
        supported = []
        for k in peaks:
            matches = np.flatnonzero(np.abs(ranges - k * dr / factor) <= p['truth_gate_bins'] * dr)
            if len(matches):
                supported.append((k, matches))
        for (a, ia), (b, ib) in itertools.combinations(supported, 2):
            if b - a < p['min_peak_separation_bins'] * factor or not any(i != j for i in ia for j in ib):
                continue
            peak = min(power[a], power[b])
            valley = float(np.min(power[a + 1:b]))
            # Bound valley depth in linear power, avoiding logarithms near 0.
            ratio = 10 ** (p['min_valley_db'] / 10)
            lower = max(0., peak - error) - ratio * (valley + error)
            upper = peak + error - ratio * max(0., valley - error)
            if lower <= 0 <= upper:
                return True
        return False

    def audit(self, geo):
        profiles, uncertainty = self.profiles(geo)
        fallback = [i for i, (power, ranges, error) in
                    enumerate(zip(profiles, geo['ranges'], uncertainty))
                    if self._ambiguous(power, ranges, error)]
        if fallback:
            subset = {key: geo[key][fallback] for key in ('local', 'ranges', 'radial')}
            profiles[fallback] = reference.predicted_profiles(self.config, subset, self.radar)
        self.calls += 1
        self.frames += len(profiles)
        self.fallback_frames += len(fallback)
        rows = [dict(frame_idx=i, **qualify(power, ranges, self.config))
                for i, (power, ranges) in enumerate(zip(profiles, geo['ranges']))]
        return summarize_rows(rows,geo['ranges'])

    def statistics(self):
        return dict(backend='complex128_batched_matmul_with_reference_boundary_fallback',
                    calls=self.calls, frames=self.frames, fallback_frames=self.fallback_frames)

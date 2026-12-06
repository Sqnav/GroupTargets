"""Offline mixed-IQ pulse-coherence audit, with GT restricted to this audit."""
import numpy as np


def matched_pulse_coherence(iq, position, velocity, instrument):
    """Far-field range/array matched pulse train for a known audit reference.

    Mixing and sidelobes remain: this is not an isolated target return. The
    phase control removes the expected constant-velocity spherical range phase.
    """
    iq=np.asarray(iq)
    if iq.shape!=tuple(instrument['iq_shape']) or not np.isfinite(iq).all():raise ValueError('Invalid audit IQ')
    q,k,ny,nz=iq.shape;fc=instrument['carrier_hz'];bw=instrument['bandwidth_hz'];pri=instrument['pulse_interval_s']
    wave=299792458./fc;times=np.arange(q)*pri
    p=np.asarray(position,float)+times[:,None]*np.asarray(velocity,float);ranges=np.linalg.norm(p,axis=1)
    if not np.isfinite(p).all() or np.any(ranges<=0):raise ValueError('Invalid audit motion reference')
    directions=p/ranges[:,None]
    # Generator uses centered subcarriers and element offsets about the array center.
    frequency=(np.arange(k)-k//2)*bw/k
    y=(np.arange(ny)-(ny-1)/2)*instrument.get('spacing_y_m',wave/2)
    z=(np.arange(nz)-(nz-1)/2)*instrument.get('spacing_z_m',wave/2)
    range_match=np.exp(4j*np.pi*ranges[:,None]*frequency[None,:]/299792458.)
    array_match=np.exp(-2j*np.pi*(directions[:,1,None,None]*y[None,:,None]+directions[:,2,None,None]*z[None,None,:])/wave)
    pulses=np.einsum('tkyz,tk,tyz->t',iq,range_match,array_match,optimize=True)/(k*ny*nz)
    dephased=pulses*np.exp(4j*np.pi*(ranges-ranges[0])/wave)
    coherence=float(abs(dephased.sum())/max(float(abs(dephased).sum()),1e-30))
    axis=np.fft.fftshift(np.fft.fftfreq(q,pri));spectrum=abs(np.fft.fftshift(np.fft.fft(pulses)))**2
    measured=float(axis[np.argmax(spectrum)])
    expected=-2*float(np.asarray(position)@np.asarray(velocity)/ranges[0])/wave
    period=1/pri;expected_alias=(expected+period/2)%period-period/2
    error=float(abs((measured-expected_alias+period/2)%period-period/2))
    return dict(expected_motion_phase_coherence=coherence,expected_doppler_hz=expected,
        expected_aliased_doppler_hz=expected_alias,measured_matched_peak_hz=measured,
        circular_doppler_error_hz=error,pulse_count=q,
        interpretation='Mixed-IQ support under a known far-field audit hypothesis; not member-isolated power or a global certification')

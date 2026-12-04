"""Fixed-grid RD, AE and joint power from one native IQ frame."""

import numpy as np
from scipy import fft

C = 299792458.0
IQ_SHAPE = (40, 128, 16, 16)
IQ_AXES = ('pulse', 'centered_subcarrier', 'array_y', 'array_z')
JOINT_SHAPE = (IQ_SHAPE[1], IQ_SHAPE[0], *IQ_SHAPE[2:])
JOINT_CHUNKS = (8, 10, *IQ_SHAPE[2:])


def sampling_grid(instrument):
    if tuple(instrument['iq_shape']) != IQ_SHAPE:
        raise ValueError(f'Expected IQ shape {IQ_SHAPE}')
    for key in ('carrier_hz', 'bandwidth_hz', 'pulse_interval_s'):
        if not np.isfinite(instrument[key]) or instrument[key] <= 0:
            raise ValueError(f'Invalid instrument {key}')
    wavelength = C / instrument['carrier_hz']
    spacings = [instrument.get(key) for key in ('spacing_y_m', 'spacing_z_m')]
    dy, dz = (wavelength / 2 if spacing is None else float(spacing) for spacing in spacings)
    if not all(np.isfinite(d) and 0 < d <= wavelength / 2 * (1 + 1e-12) for d in (dy, dz)):
        raise ValueError('Expected positive array spacings of at most half a wavelength')
    q, k, _, _ = IQ_SHAPE
    _, _, nu, nv = JOINT_SHAPE
    u = fft.fftshift(fft.fftfreq(nu, dy)) * wavelength
    v = fft.fftshift(fft.fftfreq(nv, dz)) * wavelength
    u_grid, v_grid = np.meshgrid(u, v, indexing='ij')
    forward_squared = 1 - u_grid**2 - v_grid**2
    ae_valid = forward_squared >= -1e-12
    forward = np.sqrt(np.maximum(forward_squared, 0))
    return dict(
        range_axis=np.arange(k) * C / (2 * instrument['bandwidth_hz']),
        doppler_axis=fft.fftshift(fft.fftfreq(q, instrument['pulse_interval_s'])),
        u_axis=u,
        v_axis=v,
        rd_valid=np.ones(JOINT_SHAPE[:2], dtype=bool),
        ae_valid=ae_valid,
        azimuth_deg=np.where(ae_valid, np.rad2deg(np.arctan2(u_grid, forward)), np.nan),
        elevation_deg=np.where(ae_valid, np.rad2deg(np.arcsin(np.clip(v_grid, -1, 1))), np.nan),
        spacing_y_m=dy,
        spacing_z_m=dz,
    )


def window_vectors(mode):
    if mode == 'rectangular':
        return [np.ones(size, dtype=np.float32) for size in IQ_SHAPE]
    if mode != 'hann':
        raise ValueError(f'Unknown window mode: {mode}')
    windows = [0.5 - 0.5 * np.cos(2 * np.pi * np.arange(size) / size) for size in IQ_SHAPE]
    return [(window / window.mean()).astype(np.float32) for window in windows]


def power_blocks(iq, windows):
    """Yield [range, doppler, u, v] power slabs, without a full complex FFT volume."""
    if iq.shape != IQ_SHAPE or not np.iscomplexobj(iq) or not np.isfinite(iq).all():
        raise ValueError(f'Expected finite complex IQ{IQ_SHAPE} in pulse/subcarrier/y/z order')
    weighted = np.array(iq, dtype=np.complex64, copy=True)
    for axis, window in enumerate(windows):
        shape = [1] * len(IQ_SHAPE)
        shape[axis] = len(window)
        weighted *= window.reshape(shape)
    ranged = fft.ifft(fft.ifftshift(weighted, axes=1), axis=1)
    doppler = fft.fftshift(fft.fft(ranged, axis=0), axes=0).swapaxes(0, 1)
    del weighted, ranged
    doppler /= IQ_SHAPE[0]
    for start in range(0, JOINT_SHAPE[0], JOINT_CHUNKS[0]):
        section = slice(start, start + JOINT_CHUNKS[0])
        beam = fft.fft2(doppler[section], axes=(-2, -1))
        beam = fft.fftshift(beam, axes=(-2, -1))
        beam /= IQ_SHAPE[2] * IQ_SHAPE[3]
        power = np.square(np.abs(beam))
        if not np.isfinite(power).all():
            raise ValueError('Joint power overflowed float32')
        yield section, power


def projections(iq, grid, windows, joint):
    """Write joint slabs and derive both marginals from the same linear powers."""
    rd = np.empty(JOINT_SHAPE[:2], dtype=np.float32)
    ae = np.zeros(JOINT_SHAPE[2:], dtype=np.float64)
    du = grid['u_axis'][1] - grid['u_axis'][0]
    dv = grid['v_axis'][1] - grid['v_axis'][0]
    for section, power in power_blocks(iq, windows):
        joint[section] = power
        rd[section] = power.sum(axis=(2, 3), where=grid['ae_valid'], dtype=np.float64) * du * dv
        ae += power.sum(axis=(0, 1), dtype=np.float64)
    ae = ae.astype(np.float32)
    if not np.isfinite(rd).all() or not np.isfinite(ae).all():
        raise ValueError('A power marginal overflowed float32')
    return rd, ae

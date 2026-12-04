"""Single-site sensing of point returns from calibrated frequency-domain array IQ."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
import numpy as np

C = 299_792_458.0


@dataclass(frozen=True)
class RadarConfig:
    carrier_hz: float
    bandwidth_hz: float
    pulse_interval_s: float
    spacing_y_m: float | None = None
    spacing_z_m: float | None = None
    min_snr_db: float = 14.
    peak_drop_db: float = 24.
    max_candidates: int = 16

    def __post_init__(self):
        if not all(np.isfinite(x) and x > 0 for x in
                   (self.carrier_hz, self.bandwidth_hz, self.pulse_interval_s)):
            raise ValueError("carrier_hz, bandwidth_hz and pulse_interval_s must be positive")
        for spacing in self.spacings:
            if not np.isfinite(spacing) or not 0 < spacing <= self.wavelength / 2 * (1 + 1e-12):
                raise ValueError("element spacing must be positive and at most half a wavelength")
        if not (np.isfinite(self.min_snr_db) and np.isfinite(self.peak_drop_db) and
                0 <= self.min_snr_db <= 120 and 0 < self.peak_drop_db <= 120):
            raise ValueError("detection thresholds in dB must be finite and within [0,120]")
        if isinstance(self.max_candidates, bool) or not isinstance(self.max_candidates, Integral) or self.max_candidates < 1:
            raise ValueError("max_candidates must be a positive integer")

    @property
    def wavelength(self):
        return C / self.carrier_hz

    @property
    def spacings(self):
        return tuple(self.wavelength / 2 if s is None else s
                     for s in (self.spacing_y_m, self.spacing_z_m))


def _hann(n):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def _peaks_2d(power, threshold):
    mask = power > threshold
    for da in (-1, 0, 1):
        for db in (-1, 0, 1):
            if da or db:
                mask &= power >= np.roll(power, (da, db), axis=(0, 1))
    peaks = np.argwhere(mask)
    return sorted((tuple(p) for p in peaks), key=lambda p: -power[p])


def _subbin(left, center, right):
    """Three-bin quadratic peak interpolation in log power, bounded to half a bin."""
    l, c, r = np.log(np.maximum([left, center, right], np.finfo(float).tiny))
    curvature = l - 2*c + r
    return float(np.clip(0.5*(l-r)/curvature, -0.5, 0.5)) if curvature < -1e-12 else 0.


def _shape(shape):
    if (len(shape) != 4 or any(not isinstance(n, Integral) or n < 4 for n in shape)
            or np.prod(shape, dtype=float) > 8_000_000 or shape[2]*shape[3] > 65536):
        raise ValueError("expected (pulses, subcarriers, y elements, z elements), each >= 4; at most 8M samples or 65536 elements")
    return tuple(int(n) for n in shape)


def detect_iq(iq, config: RadarConfig) -> list[dict]:
    """Estimate anonymous peaks. Input shape (Q,K,Ny,Nz); output fields in README."""
    x = np.asarray(iq)
    q, k, ny, nz = _shape(x.shape)
    if not np.iscomplexobj(x) or not np.all(np.isfinite(x)):
        raise ValueError("IQ must contain finite complex calibrated channel samples")
    # Legacy range_doppler convention: centered frequencies, inverse transform in K,
    # FFT in pulse time, positive receding velocity gives negative Doppler.
    wr, wt = _hann(k), _hann(q)
    profiles = np.fft.ifft(np.fft.ifftshift(x * wr[None, :, None, None], axes=1), axis=1) * (k / wr.sum())
    rd = np.fft.fft(profiles * wt[:, None, None, None], axis=0) / wt.sum()
    rd_power = np.mean(np.abs(rd)**2, axis=(2, 3))
    if not np.isfinite(rd_power).all():
        raise ValueError("IQ power exceeds numerical dynamic range")
    strongest = rd_power.max()
    if strongest == 0:
        return []
    # Median assumes an RD map with a minority of occupied cells. Not calibrated CFAR.
    floor = max(float(np.median(rd_power)), strongest * 1e-14, np.finfo(float).tiny)
    rd_threshold = max(floor * 10**(config.min_snr_db/10), strongest * 10**(-config.peak_drop_db/10))
    dy, dz = config.spacings
    wavelength = config.wavelength
    range_step = C / (2*config.bandwidth_hz)
    velocity_step = wavelength / (2*q*config.pulse_interval_s)
    # Zero padding refines the scan grid only. Front half-space x>0.
    my, mz = 4*ny, 4*nz
    uy = np.fft.fftfreq(my, d=dy/wavelength)
    uz = np.fft.fftfreq(mz, d=dz/wavelength)
    valid = uy[:,None]**2 + uz[None,:]**2 < 1 - 1e-6
    window = np.outer(_hann(ny), _hann(nz))
    angle_floor = floor * np.sum(window**2) / window.sum()**2
    candidates = []
    for j, h in _peaks_2d(rd_power, rd_threshold)[:4*config.max_candidates]:
        dr = _subbin(rd_power[j,(h-1)%k], rd_power[j,h], rd_power[j,(h+1)%k])
        dv = _subbin(rd_power[(j-1)%q,h], rd_power[j,h], rd_power[(j+1)%q,h])
        r = ((h+dr) % k)*range_step
        v = -(((j+dv+q/2) % q)-q/2)*velocity_step
        snapshot = rd[j,h]
        beam = np.fft.fft2(snapshot * window, s=(my,mz)) / window.sum()
        bp = np.where(valid, np.abs(beam)**2, -np.inf)
        th = max(angle_floor * 10**(config.min_snr_db/10), bp.max() * 10**(-config.peak_drop_db/10))
        peaks = _peaks_2d(bp, th)
        selected = []
        for iy, iz in peaks:
            # Suppress within approximately one original spatial bin on both axes.
            if any(min(abs(iy-a), my-abs(iy-a)) <= 4 and
                   min(abs(iz-b), mz-abs(iz-b)) <= 4 for a,b in selected):
                continue
            selected.append((iy, iz))
            if len(selected) >= config.max_candidates:
                break
        for iy, iz in selected:
            y, z = uy[iy], uz[iz]
            ux = np.sqrt(max(1-y*y-z*z, 1e-12))
            direction = np.array([ux,y,z])
            # Approximate error scale rather than a calibrated statistical posterior.
            jac = np.array([[ux, -r*y/ux, -r*z/ux],[y,r,0.],[z,0.,r]])
            scales = np.array([range_step, wavelength/(ny*dy), wavelength/(nz*dz)])
            cov = (jac*scales) @ (jac*scales).T
            steering = np.exp(2j*np.pi*(np.arange(ny)[:,None]*dy*y + np.arange(nz)[None,:]*dz*z)/wavelength)
            amp = np.vdot(steering, snapshot) / (ny*nz)
            residual = float(np.sum(np.abs(snapshot-amp*steering)**2) / max(np.sum(np.abs(snapshot)**2), np.finfo(float).tiny))
            ambiguity = "unverified_peak"
            if len(selected) > 1:
                ambiguity = "shared_range_doppler_cell"
            elif residual > 0.25:
                ambiguity = "spatial_model_mismatch"
            candidates.append({
                "xyz_local_m": (r*direction).tolist(), "covariance_m2": cov.tolist(),
                "range_m": float(r), "azimuth_rad": float(np.arctan2(y,ux)),
                "elevation_rad": float(np.arcsin(z)), "radial_velocity_m_s": float(v),
                "ambiguity": ambiguity, "confirmed_individual": False,
                "power": float(bp[iy,iz]),
                "snr_proxy_db": float(10*np.log10(max(bp[iy,iz],np.finfo(float).tiny)/angle_floor)),
                "spatial_residual_fraction": residual,
            })
    return sorted(candidates, key=lambda obj: -obj["power"])[:config.max_candidates]


def synthesize_iq(config: RadarConfig, shape, scatterers, *, noise_std=0., seed=0):
    """Simulation fixture: [(xyz_local_m, receding radial_velocity_m_s, complex_amplitude)]."""
    q,k,ny,nz = _shape(shape)
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std is nonnegative complex RMS noise")
    wave = config.wavelength
    dy,dz = config.spacings
    freq = (np.arange(k)-k//2)*config.bandwidth_hz/k
    t = np.arange(q)*config.pulse_interval_s
    x = np.zeros((q,k,ny,nz),dtype=complex)
    for xyz, v, amplitude in scatterers:
        p = np.asarray(xyz,dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all() or p[0] <= 0 or not np.isfinite(v) or not np.isfinite(amplitude):
            raise ValueError("scatterer requires a finite front-hemisphere XYZ, velocity and amplitude")
        r = np.linalg.norm(p)
        speed_limit = wave / (4*config.pulse_interval_s)
        if r >= C*k/(2*config.bandwidth_hz) or abs(v) >= speed_limit:
            raise ValueError("test scatterer outside unambiguous range/velocity interval")
        u = p/r
        arr = np.exp(2j*np.pi*(np.arange(ny)[:,None]*dy*u[1] + np.arange(nz)[None,:]*dz*u[2])/wave)
        wr = np.exp(-2j*np.pi*2*freq*r/C)
        wd = np.exp(-2j*np.pi*2*t*v/wave)
        x += amplitude*wd[:,None,None,None]*wr[None,:,None,None]*arr[None,None,:,:]
    if noise_std:
        rng = np.random.default_rng(seed)
        x += (noise_std/np.sqrt(2))*(rng.standard_normal(x.shape)+1j*rng.standard_normal(x.shape))
    return x

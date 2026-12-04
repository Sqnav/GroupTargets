"""Validated CPU kernels and an explicitly versioned CUDA echo backend.

Complex128 accumulation order, all input checks, random draws and the quality
profile's original axes/reductions are preserved. The validated production shape
uses SciPy's double FFT with two workers. Other shapes use the original profile.
Approved source hashes remain guarded; removing persistence does not alter the retained RF numerical functions.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import re

import numpy as np
import scipy
from scipy import fft

from radar_signal import processor
import range_separation

ROOT = Path(__file__).resolve().parents[1]
BACKEND = "complex128_pulse_blocks_scipy_double_axis1_v1"
CUDA_BACKEND = 'torch_cuda_complex128_echo_v1'
PULSE_BLOCK = 8
FFT_WORKERS = 2
FFT_SHAPE = (40, 512, 16, 16)
VALIDATED_NUMPY_VERSION = "2.2.5"
VALIDATED_SCIPY_VERSION = "1.15.3"
REFERENCE_SHA256 = {
    "scripts/generate_echoes.py": "b4efd41819abaa54dfd2b6a27c1fc59dc5b63f48792ad9282f1f2cc4c7f8fb0d",
    "scripts/range_separation.py": "5620da277642d5162a4fd5851f5511ae52d33ea40af1f7e901037ee30fb91ecc",
    "scripts/radar_signal/processor.py": "f168979ce5da3fef45c6ea1444e5d11454f93e800d86bb49f7e44f147d2d8ade",
}
_CUDA_STATISTICS=dict(synthesis_calls=0,range_fft_calls=0,synthesized_complex_samples=0)
_ACTIVE_MANIFEST=None


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compute_device():
    """The worker explicitly selects CPU or one visible logical CUDA device."""
    value=os.environ.get('CGT_COMPUTE_DEVICE','cpu')
    if value!='cpu' and re.fullmatch(r'cuda:[0-9]+',value) is None:
        raise ValueError('CGT_COMPUTE_DEVICE must be cpu or cuda:N')
    return value


@lru_cache(maxsize=16)
def _device_manifest(device,visible,physical_index,physical_uuid):
    if device=='cpu':return dict(device='cpu')
    import torch
    index=int(device.split(':')[1])
    if not torch.cuda.is_available() or index>=torch.cuda.device_count():
        raise RuntimeError('Requested CUDA compute device is unavailable: '+device)
    properties=torch.cuda.get_device_properties(index)
    actual_uuid=str(getattr(properties,'uuid','')) or None
    if physical_uuid and actual_uuid and physical_uuid.removeprefix('GPU-')!=actual_uuid.removeprefix('GPU-'):
        raise ValueError('CGT_GPU_UUID does not match the selected CUDA device')
    return dict(device=device,torch_version=str(torch.__version__),cuda_version=torch.version.cuda,
        gpu_name=properties.name,compute_capability=[properties.major,properties.minor],gpu_uuid=actual_uuid,
        cuda_visible_devices=visible,physical_gpu_index=physical_index,physical_gpu_uuid=physical_uuid)


def compute_device_manifest():
    return dict(_device_manifest(compute_device(),os.environ.get('CUDA_VISIBLE_DEVICES'),
        os.environ.get('CGT_GPU'),os.environ.get('CGT_GPU_UUID')))


def cuda_backend_identity():
    """Freeze the CUDA implementation and the worker's actual physical device."""
    runtime=compute_device_manifest()
    if runtime['device']=='cpu':return None
    identity={key:runtime[key] for key in ('torch_version','cuda_version','gpu_name','compute_capability','gpu_uuid')}
    if not identity['gpu_uuid']:raise RuntimeError('CUDA echo provenance requires the actual physical GPU UUID')
    identity['gpu_uuid']=str(identity['gpu_uuid']).removeprefix('GPU-')
    return dict(backend=CUDA_BACKEND,device_kind='cuda',accumulation_dtype='complex128',
        fft_dtype='complex128',output_dtype='complex64',backend_sha256=sha256(__file__),
        numpy_version=np.__version__,device_identity=identity)


def validate_frozen_cuda_backend(identity):
    """Validate frozen GPU software provenance in a CPU coordinator, without CUDA.

    Hardware UUID is frozen evidence here. The actual generating/verifying child
    must independently match its live CUDA UUID before it can reuse any IQ.
    """
    import torch
    expected=dict(backend=CUDA_BACKEND,device_kind='cuda',accumulation_dtype='complex128',
        fft_dtype='complex128',output_dtype='complex64',backend_sha256=sha256(__file__),
        numpy_version=np.__version__)
    if not isinstance(identity,dict) or set(identity)!=set(expected)|{'device_identity'}:
        raise ValueError('Invalid frozen CUDA backend provenance')
    if any(identity[key]!=value for key,value in expected.items()):
        raise ValueError('Frozen CUDA backend implementation/dtype/NumPy revision changed')
    device=identity['device_identity']
    required={'torch_version','cuda_version','gpu_name','compute_capability','gpu_uuid'}
    if not isinstance(device,dict) or set(device)!=required:
        raise ValueError('Invalid frozen CUDA device identity')
    if device['torch_version']!=str(torch.__version__) or device['cuda_version']!=torch.version.cuda:
        raise ValueError('Frozen CUDA Torch/runtime version changed')
    if (not isinstance(device['gpu_name'],str) or not device['gpu_name'] or
        not isinstance(device['compute_capability'],list) or len(device['compute_capability'])!=2 or
        any(type(value) is not int or value<0 for value in device['compute_capability']) or
        not isinstance(device['gpu_uuid'],str) or re.fullmatch(r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}',device['gpu_uuid']) is None):
        raise ValueError('Invalid frozen CUDA physical GPU identity')
    return dict(identity,device_identity=dict(device))


def backend_manifest():
    actual = {relative: sha256(ROOT / relative) for relative in REFERENCE_SHA256}
    if actual != REFERENCE_SHA256:
        raise RuntimeError("Echo acceleration requires the validated original source revisions; "
                           "use the original generator or revalidate this backend")
    if np.__version__ != VALIDATED_NUMPY_VERSION:
        raise RuntimeError("Echo acceleration has not been validated for NumPy " + np.__version__)
    if scipy.__version__ != VALIDATED_SCIPY_VERSION:
        raise RuntimeError("Echo acceleration has not been validated for SciPy " + scipy.__version__)
    if compute_device()!='cpu':
        return dict(cuda_backend_identity(),runtime_device=compute_device_manifest(),
            original_source_sha256=actual,pulse_block=PULSE_BLOCK,fft_axis=1,
            range_profile_backend='torch CUDA complex128 IFFT and float64 reductions',
            noise_backend='original NumPy CPU SeedSequence draws; unchanged frame and station seed rules',
            provenance_policy='Distinct CUDA provenance; numerical equivalence only, no CPU bitwise-identity claim')
    return dict(backend=BACKEND, pulse_block=PULSE_BLOCK, numpy_version=np.__version__,
                scipy_version=scipy.__version__, fft_workers=FFT_WORKERS, fft_axis=1,
                fft_dtype="complex128", profile_reduction_axes=[2, 3],
                accelerated_profile_shape=list(FFT_SHAPE), range_oversampling=4,
                accumulation_dtype="complex128", output_precision="unchanged original complex64 conversion",
                range_profile_backend="scipy_double_axis1; original numpy fallback for other shapes/dtypes/oversampling",
                original_source_sha256=actual, backend_sha256=sha256(__file__),
                provenance_policy="Original IQ format/provenance and seeds preserved; this separately recorded "
                                  "implementation uses validated bitwise-equivalent blocking and fixed-axis double FFT")


def synthesize_iq(config: processor.RadarConfig, shape, scatterers, *, noise_std=0., seed=0):
    """Original public contract and arithmetic, with bounded pulse temporaries."""
    q, k, ny, nz = processor._shape(shape)
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std is nonnegative complex RMS noise")
    wave = config.wavelength
    dy, dz = config.spacings
    freq = (np.arange(k)-k//2)*config.bandwidth_hz/k
    t = np.arange(q)*config.pulse_interval_s
    x = np.zeros((q, k, ny, nz), dtype=complex)
    for xyz, v, amplitude in scatterers:
        p = np.asarray(xyz, dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all() or p[0] <= 0 or not np.isfinite(v) or not np.isfinite(amplitude):
            raise ValueError("scatterer requires a finite front-hemisphere XYZ, velocity and amplitude")
        r = np.linalg.norm(p)
        speed_limit = wave / (4*config.pulse_interval_s)
        if r >= processor.C*k/(2*config.bandwidth_hz) or abs(v) >= speed_limit:
            raise ValueError("test scatterer outside unambiguous range/velocity interval")
        u = p/r
        arr = np.exp(2j*np.pi*(np.arange(ny)[:, None]*dy*u[1] + np.arange(nz)[None, :]*dz*u[2])/wave)
        wr = np.exp(-2j*np.pi*2*freq*r/processor.C)
        wd = np.exp(-2j*np.pi*2*t*v/wave)
        for first in range(0, q, PULSE_BLOCK):
            x[first:first+PULSE_BLOCK] += (
                amplitude*wd[first:first+PULSE_BLOCK, None, None, None]
                *wr[None, :, None, None]*arr[None, None, :, :])
    if noise_std:
        rng = np.random.default_rng(seed)
        x += (noise_std/np.sqrt(2))*(rng.standard_normal(x.shape)+1j*rng.standard_normal(x.shape))
    return x


def measured_profile(iq, oversampling=4):
    """Accelerate only the validated production case; preserve other contracts."""
    if (iq.shape != FFT_SHAPE or iq.dtype != np.dtype(np.complex64) or oversampling != 4):
        return range_separation.measured_profile(iq, oversampling)
    q, k, _, _ = iq.shape
    wr = range_separation.hann(k)
    wt = range_separation.hann(q)**2
    result = np.zeros(k*oversampling)
    for start in range(0,q,4):
        # Keep axis=1, complex128 window multiplication, normalization order,
        # mean axes and pulse reduction exactly as in the original implementation.
        x = fft.ifft(iq[start:start+4]*wr[None,:,None,None],n=k*oversampling,
                     axis=1,workers=FFT_WORKERS)*k*oversampling/wr.sum()
        result += np.sum(np.mean(abs(x)**2,axis=(2,3))*wt[start:start+4,None],axis=0)/wt.sum()
    return result


def cuda_synthesize_iq(config: processor.RadarConfig, shape, scatterers, *, noise_std=0., seed=0):
    """Execute complex128 scatterer phase/exponential/product accumulation on CUDA."""
    import torch
    device=compute_device_manifest()['device']
    if device=='cpu':raise RuntimeError('CUDA synthesis requires an explicit CUDA worker')
    q,k,ny,nz=processor._shape(shape)
    if not np.isfinite(noise_std) or noise_std<0:raise ValueError('noise_std is nonnegative complex RMS noise')
    wave=config.wavelength;dy,dz=config.spacings
    frequency=torch.as_tensor((np.arange(k)-k//2)*config.bandwidth_hz/k,dtype=torch.float64,device=device)
    times=torch.as_tensor(np.arange(q)*config.pulse_interval_s,dtype=torch.float64,device=device)
    iy=torch.arange(ny,dtype=torch.float64,device=device)[:,None]
    iz=torch.arange(nz,dtype=torch.float64,device=device)[None,:]
    x=torch.zeros((q,k,ny,nz),dtype=torch.complex128,device=device)
    for xyz,velocity,amplitude in scatterers:
        p=np.asarray(xyz,dtype=float)
        if p.shape!=(3,) or not np.isfinite(p).all() or p[0]<=0 or not np.isfinite(velocity) or not np.isfinite(amplitude):
            raise ValueError('scatterer requires a finite front-hemisphere XYZ, velocity and amplitude')
        r=np.linalg.norm(p)
        if r>=processor.C*k/(2*config.bandwidth_hz) or abs(velocity)>=wave/(4*config.pulse_interval_s):
            raise ValueError('test scatterer outside unambiguous range/velocity interval')
        u=p/r
        array=torch.exp(2j*np.pi*(iy*dy*u[1]+iz*dz*u[2])/wave)
        wr=torch.exp(-2j*np.pi*2*frequency*r/processor.C)
        wd=torch.exp(-2j*np.pi*2*times*velocity/wave)
        for first in range(0,q,PULSE_BLOCK):
            x[first:first+PULSE_BLOCK]+=amplitude*wd[first:first+PULSE_BLOCK,None,None,None]*wr[None,:,None,None]*array[None,None,:,:]
    if noise_std:
        rng=np.random.default_rng(seed)
        noise=(noise_std/np.sqrt(2))*(rng.standard_normal(tuple(x.shape))+1j*rng.standard_normal(tuple(x.shape)))
        x+=torch.as_tensor(noise,dtype=torch.complex128,device=device)
    result=x.cpu().numpy()
    _CUDA_STATISTICS['synthesis_calls']+=1
    _CUDA_STATISTICS['synthesized_complex_samples']+=int(result.size)
    return result


def cuda_measured_profile(iq,oversampling=4):
    """Range FFT and original weighted channel/pulse reduction on the GPU."""
    import torch
    device=compute_device_manifest()['device']
    if device=='cpu':raise RuntimeError('CUDA range FFT requires an explicit CUDA worker')
    q,k,_,_=iq.shape
    wr=torch.as_tensor(range_separation.hann(k),dtype=torch.float64,device=device)
    wt=torch.as_tensor(range_separation.hann(q)**2,dtype=torch.float64,device=device)
    signal=torch.as_tensor(np.asarray(iq),device=device)
    result=torch.zeros(k*oversampling,dtype=torch.float64,device=device)
    for first in range(0,q,4):
        transformed=torch.fft.ifft(signal[first:first+4].to(torch.complex128)*wr[None,:,None,None],
            n=k*oversampling,dim=1)*k*oversampling/wr.sum()
        result+=(transformed.abs().square().mean(dim=(2,3))*wt[first:first+4,None]).sum(dim=0)/wt.sum()
    result=result.cpu().numpy()
    _CUDA_STATISTICS['range_fft_calls']+=1
    return result


@contextmanager
def accelerated_generation(generator):
    """Temporarily patch equivalent kernels, restoring both on every exit."""
    global _ACTIVE_MANIFEST
    synthesis,profile=(cuda_synthesize_iq,cuda_measured_profile) if compute_device()!='cpu' else (synthesize_iq,measured_profile)
    if generator.synthesize_iq is synthesis and generator.measured_profile is profile:
        if _ACTIVE_MANIFEST is None:raise RuntimeError('Missing active echo backend manifest')
        yield _ACTIVE_MANIFEST
        return
    manifest = backend_manifest()
    if generator.synthesize_iq is not processor.synthesize_iq:
        raise RuntimeError("Refusing to replace an unknown existing echo synthesis backend")
    if generator.measured_profile is not range_separation.measured_profile:
        raise RuntimeError("Refusing to replace an unknown existing range-profile backend")
    original = generator.synthesize_iq
    original_profile = generator.measured_profile
    previous_manifest=_ACTIVE_MANIFEST
    if compute_device()!='cpu':
        for key in _CUDA_STATISTICS:_CUDA_STATISTICS[key]=0
        manifest['cuda_statistics']=_CUDA_STATISTICS
    _ACTIVE_MANIFEST=manifest
    generator.synthesize_iq = synthesis
    generator.measured_profile = profile
    try:
        yield manifest
    finally:
        generator.synthesize_iq = original
        generator.measured_profile = original_profile
        _ACTIVE_MANIFEST=previous_manifest

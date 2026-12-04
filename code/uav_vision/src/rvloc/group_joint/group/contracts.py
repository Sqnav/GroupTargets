"""GT-free member contracts. base_local uses the episode's fixed station axes."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Members:
    ids: np.ndarray
    positions: np.ndarray
    covariance: np.ndarray
    confidence: np.ndarray
    valid: np.ndarray
    image_centers: np.ndarray
    rays: np.ndarray
    appearance: np.ndarray
    association_confidence: np.ndarray
    velocities: np.ndarray
    velocity_valid: np.ndarray

    def __post_init__(self):
        self.ids=np.asarray(self.ids)
        n=len(self.ids)
        expected=dict(positions=(n,3),covariance=(n,3,3),confidence=(n,),valid=(n,),
            image_centers=(n,2),rays=(n,3),association_confidence=(n,),velocities=(n,3),velocity_valid=(n,))
        if len(set(self.ids.tolist()))!=n:raise ValueError('Duplicate track IDs in frame')
        for name,shape in expected.items():
            if np.asarray(getattr(self,name)).shape!=shape:raise ValueError(f'{name}: expected {shape}')
            setattr(self,name,np.asarray(getattr(self,name)))
        self.appearance=np.asarray(self.appearance)
        if self.appearance.shape!=(n,1024):raise ValueError('Expected ROI [N,1024]')
        self.valid=(np.asarray(self.valid,bool)&np.isfinite(self.positions).all(axis=1)
            &np.isfinite(self.covariance).all(axis=(1,2))&np.isfinite(self.confidence)
            &(self.confidence>=0)&(self.confidence<=1))
        for i in np.flatnonzero(self.valid):
            if not np.allclose(self.covariance[i],self.covariance[i].T,atol=1e-6) or np.linalg.eigvalsh(self.covariance[i]).min() < -1e-6:
                raise ValueError('Member localization covariance must be symmetric PSD')
        association_finite=np.isfinite(self.association_confidence)
        self.association_confidence=np.where(association_finite,np.clip(self.association_confidence,0,1),0.)
        self.velocity_valid=(np.asarray(self.velocity_valid,bool)&self.valid
            &np.isfinite(self.velocities).all(axis=1)&association_finite)


def localization_covariance(ray,mu,sigma,focal,pixel_std=2.):
    """Longitudinal calibrated variance + explicitly assumed transverse pixel noise."""
    ray=np.asarray(ray,float)
    if not np.allclose(np.linalg.norm(ray,axis=-1),1,atol=1e-5):raise ValueError('Nonunit rays')
    outer=ray[:,:,None]*ray[:,None,:]
    return sigma[:,None,None]**2*outer+(mu*pixel_std/focal)[:,None,None]**2*(np.eye(3)[None]-outer)


def base_transform(metadata):
    origin=np.asarray(metadata['station_position_ned_m'],float)
    basis=np.asarray(metadata['array_basis_in_ned'],float)  # columns are local axes in NED
    if origin.shape!=(3,) or basis.shape!=(3,3) or not np.isfinite(origin).all() or not np.allclose(basis.T@basis,np.eye(3),atol=1e-6):
        raise ValueError('Invalid fixed station extrinsics')
    return origin,basis


def physical_time(frame_index,metadata):
    interval=float(metadata['frame_interval_s'])
    if not np.isfinite(interval) or interval<=0:raise ValueError('Missing physical frame interval')
    return float(frame_index)*interval

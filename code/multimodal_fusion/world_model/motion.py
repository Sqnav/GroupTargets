"""Causal interacting multiple-model motion filter, using physical seconds.

State order is [px, py, pz, vx, vy, vz, ax, ay, az]. Modes are CV, CA,
and horizontal coordinated turn (CT). Position observations alone are used.
The CT angular rate is estimated from consecutive *past posterior velocities*;
it is fixed during one prediction. Its transition Jacobian is therefore exact
conditional on that estimated rate, with additional rate uncertainty in Q.

Default configuration (noise values are standard deviations):
  initial_velocity_std_m_s=20, initial_acceleration_std_m_s2=5;
  cv_acceleration_noise=2, ca_jerk_noise=1, ct_acceleration_noise=2;
  mode_transition_rate=.05: total continuous-time exit rate, per second;
  initial_mode_probabilities=[.5,.3,.2];
  max_turn_rate_rad_s=1, turn_rate_smoothing=.35 per second,
  turn_rate_history_s=2, turn_min_speed_m_s=.5;
  turn_rate_uncertainty_rad_s=.15, covariance_floor=1e-8;
  innovation_gate_chi2=25: covariance inflation for large innovations;
  minimum_mode_probability=1e-8.

Acceleration/jerk process noises are continuous-time white-noise densities.
Optional mode_transition_rates is a 3x3 off-diagonal rate matrix; diagonal
entries are ignored and reconstructed as minus each row's exit rate.
"""
import numpy as np
from scipy.linalg import expm


DEFAULTS=dict(initial_velocity_std_m_s=20.,initial_acceleration_std_m_s2=5.,
    cv_acceleration_noise=2.,ca_jerk_noise=1.,ct_acceleration_noise=2.,
    mode_transition_rate=.05,initial_mode_probabilities=[.5,.3,.2],
    max_turn_rate_rad_s=1.,turn_rate_smoothing=.35,turn_rate_history_s=2.,turn_min_speed_m_s=.5,
    turn_rate_uncertainty_rad_s=.15,covariance_floor=1e-8,
    innovation_gate_chi2=25.,minimum_mode_probability=1e-8)


def _vector(value,name):
    value=np.asarray(value,float)
    if value.shape!=(3,) or not np.isfinite(value).all():raise ValueError(name+' must be a finite three-vector')
    return value


def _psd(matrix,floor=1e-8):
    matrix=np.asarray(matrix,float)
    matrix=(matrix+matrix.T)*.5
    if not np.isfinite(matrix).all():raise ValueError('Nonfinite state covariance')
    values,vectors=np.linalg.eigh(matrix)
    if values.min()<floor:matrix=(vectors*np.maximum(values,floor))@vectors.T
    return (matrix+matrix.T)*.5


def _covariance(value,size,name,floor=1e-8):
    value=np.asarray(value,float)
    if value.shape!=(size,size) or not np.isfinite(value).all():raise ValueError(name+' has invalid dimensions or nonfinite values')
    if not np.allclose(value,value.T,rtol=1e-7,atol=1e-9):raise ValueError(name+' must be symmetric')
    tolerance=1e-8*max(1.,float(np.linalg.norm(value,ord=2)))
    if np.linalg.eigvalsh(value).min() < -tolerance:raise ValueError(name+' must be positive semidefinite')
    return _psd(value,floor)


def _white_acceleration(dt,noise):
    """Integrated white acceleration covariance in position/velocity order."""
    result=np.zeros((6,6));eye=np.eye(3);variance=noise*noise
    result[:3,:3]=eye*(variance*dt**3/3)
    result[:3,3:]=result[3:,:3]=eye*(variance*dt**2/2)
    result[3:,3:]=eye*(variance*dt)
    return result


def _ca_transition(dt,noise):
    f=np.eye(9);eye=np.eye(3)
    f[:3,3:6]=eye*dt;f[:3,6:]=eye*(.5*dt*dt);f[3:6,6:]=eye*dt
    q=np.kron(np.array([[dt**5/20,dt**4/8,dt**3/6],
        [dt**4/8,dt**3/3,dt**2/2],[dt**3/6,dt**2/2,dt]]),eye)*(noise*noise)
    return f,q


def _cv_transition(dt,noise):
    f=np.zeros((9,9));f[:6,:6]=np.eye(6);f[:3,3:6]=np.eye(3)*dt
    q=np.zeros((9,9));q[:6,:6]=_white_acceleration(dt,noise)
    # CV has no persistent acceleration state. A finite fresh acceleration
    # variance permits switching to CA without declaring acceleration known.
    q[6:,6:]=np.eye(3)*noise*noise
    return f,q


def _ct_matrix(dt,rate):
    angle=rate*dt;c=np.cos(angle);s=np.sin(angle)
    # sinc forms retain the exact CV limit at zero turn rate.
    a=dt*np.sinc(angle/np.pi)
    b=dt*(angle/2)*np.sinc(angle/(2*np.pi))**2
    rotation=np.array([[c,-s],[s,c]])
    f=np.zeros((9,9));f[:3,:3]=np.eye(3)
    f[:2,3:5]=[[a,-b],[b,a]];f[2,5]=dt
    f[3:5,3:5]=rotation;f[5,5]=1.
    f[6:8,3:5]=rate*np.array([[0.,-1.],[1.,0.]])@rotation
    return f


def _ct_transition(dt,rate,noise,state,rate_std):
    f=_ct_matrix(dt,rate)
    # Noise in final velocity also perturbs the implied centripetal acceleration.
    transform=np.zeros((9,6));transform[:6,:6]=np.eye(6)
    transform[6,4]=-rate;transform[7,3]=rate
    q=transform@_white_acceleration(dt,noise)@transform.T
    q[6:,6:]+=np.eye(3)*noise*noise
    if rate_std>0:
        step=1e-5/max(1.,dt)
        derivative=(_ct_matrix(dt,rate+step)@state-_ct_matrix(dt,rate-step)@state)/(2*step)
        q+=np.outer(derivative,derivative)*(rate_std*rate_std)
    return f,q


class IMMFilter:
    """Three-mode filter. Public .x/.P are moment-matched mixtures (copies).

    `predict(dt)` advances all modes by dt seconds and mixes mode histories.
    `update(position,covariance,dt_since_observation)` never predicts again;
    that optional interval is used only to establish/estimate causal velocity
    history. With no argument, elapsed prediction time is used. Initial zero
    velocity is an uncertain prior and velocity_valid remains false until a
    second position observation with a positive physical interval arrives.
    """
    mode_names=('CV','CA','CT')

    def __init__(self,position,covariance,config=None):
        self.config={**DEFAULTS,**(config or {})}
        c=self.config
        for key in DEFAULTS:
            if key=='initial_mode_probabilities':continue
            if not np.isfinite(c[key]) or c[key]<0:raise ValueError('Invalid IMM option '+key)
        if c['covariance_floor']<=0 or not 0<c['turn_rate_smoothing']<=1 or c['innovation_gate_chi2']<=0 or c['turn_rate_history_s']<=0:
            raise ValueError('Invalid covariance floor, turn smoothing or innovation gate')
        if c['minimum_mode_probability']>=1/3:raise ValueError('minimum_mode_probability must be below 1/3')
        position=_vector(position,'position');r=_covariance(covariance,3,'position covariance',c['covariance_floor'])
        weights=np.asarray(c['initial_mode_probabilities'],float)
        if weights.shape!=(3,) or not np.isfinite(weights).all() or np.any(weights<0) or weights.sum()<=0:
            raise ValueError('Invalid initial IMM mode probabilities')
        self.mode_probabilities=weights/weights.sum()
        self._states=np.zeros((3,9));self._states[:,:3]=position
        p=np.zeros((9,9));p[:3,:3]=r
        p[3:6,3:6]=np.eye(3)*c['initial_velocity_std_m_s']**2
        p[6:,6:]=np.eye(3)*c['initial_acceleration_std_m_s2']**2
        self._covariances=np.repeat(_psd(p,c['covariance_floor'])[None],3,axis=0)
        if 'mode_transition_rates' in c:
            rates=np.asarray(c['mode_transition_rates'],float).copy()
            if rates.shape!=(3,3) or not np.isfinite(rates).all():raise ValueError('Invalid mode transition rates')
            np.fill_diagonal(rates,0.)
            if np.any(rates<0):raise ValueError('Off-diagonal transition rates must be nonnegative')
        else:rates=(np.ones((3,3))-np.eye(3))*(c['mode_transition_rate']/2)
        np.fill_diagonal(rates,-rates.sum(axis=1));self._generator=rates
        self.turn_rate_rad_s=0.;self.velocity_valid=False
        self._time_since_observation=0.;self._last_observation_position=position.copy()
        self._last_posterior_velocity=None
        self._observation_time=0.;self._velocity_history=[]
        self.last_innovation_mahalanobis=None;self.last_update_weight=1.

    @property
    def x(self):return (self.mode_probabilities[:,None]*self._states).sum(axis=0)

    @property
    def P(self):
        center=self.x;delta=self._states-center
        mixture=np.sum(self.mode_probabilities[:,None,None]*(self._covariances+delta[:,:,None]*delta[:,None,:]),axis=0)
        return _psd(mixture,self.config['covariance_floor'])

    def predict(self,dt):
        dt=float(dt)
        if not np.isfinite(dt) or dt<=0:raise ValueError('Prediction interval must be positive physical seconds')
        transition=np.maximum(expm(self._generator*dt),0.)
        transition/=transition.sum(axis=1,keepdims=True)
        prior=self.mode_probabilities@transition
        mixing=self.mode_probabilities[:,None]*transition/np.maximum(prior[None,:],np.finfo(float).tiny)
        states=np.einsum('ij,ik->jk',mixing,self._states);covariances=[]
        for j in range(3):
            difference=self._states-states[j]
            covariance=np.sum(mixing[:,j,None,None]*(self._covariances+difference[:,:,None]*difference[:,None,:]),axis=0)
            covariances.append(_psd(covariance,self.config['covariance_floor']))
        c=self.config
        transitions=[_cv_transition(dt,c['cv_acceleration_noise']),_ca_transition(dt,c['ca_jerk_noise']),
            _ct_transition(dt,self.turn_rate_rad_s,c['ct_acceleration_noise'],states[2],c['turn_rate_uncertainty_rad_s'])]
        for j,(f,q) in enumerate(transitions):
            self._states[j]=f@states[j]
            self._covariances[j]=_psd(f@covariances[j]@f.T+q,c['covariance_floor'])
        self.mode_probabilities=prior/prior.sum();self._time_since_observation+=dt

    def update(self,position,covariance,dt_since_observation=None):
        z=_vector(position,'position');c=self.config;r=_covariance(covariance,3,'measurement covariance',c['covariance_floor'])
        dt=self._time_since_observation if dt_since_observation is None else float(dt_since_observation)
        if not np.isfinite(dt) or dt<0:raise ValueError('Observation history interval must be nonnegative')
        h=np.zeros((3,9));h[:,:3]=np.eye(3);identity=np.eye(9)
        logs=[];inflations=[];distances=[]
        for j in range(3):
            p=self._covariances[j];innovation=z-self._states[j,:3]
            nominal=_psd(p[:3,:3]+r,c['covariance_floor'])
            distance=float(innovation@np.linalg.solve(nominal,innovation))
            inflation=max(1.,distance/c['innovation_gate_chi2'])
            effective_r=r*min(inflation,1e12)
            s=_psd(p[:3,:3]+effective_r,c['covariance_floor'])
            gain=np.linalg.solve(s,p[:,:3].T).T
            self._states[j]+=gain@innovation
            residual=identity-gain@h
            self._covariances[j]=_psd(residual@p@residual.T+gain@effective_r@gain.T,c['covariance_floor'])
            sign,logdet=np.linalg.slogdet(s)
            if sign<=0:raise ValueError('Innovation covariance is not positive definite')
            logs.append(-.5*(3*np.log(2*np.pi)+logdet+innovation@np.linalg.solve(s,innovation)))
            distances.append(distance);inflations.append(inflation)
        logweights=np.log(np.maximum(self.mode_probabilities,np.finfo(float).tiny))+np.asarray(logs)
        logweights-=np.max(logweights);weights=np.exp(logweights)
        weights=np.maximum(weights/weights.sum(),c['minimum_mode_probability'])
        self.mode_probabilities=weights/weights.sum()
        self.last_innovation_mahalanobis=float(self.mode_probabilities@np.asarray(distances))
        self.last_update_weight=float(self.mode_probabilities@(1/np.asarray(inflations)))
        posterior_velocity=self.x[3:6].copy()
        if dt>0:
            self.velocity_valid=True
            self._observation_time+=dt
            self._velocity_history.append((self._observation_time,posterior_velocity[:2].copy()))
            cutoff=self._observation_time-c['turn_rate_history_s']
            self._velocity_history=[row for row in self._velocity_history if row[0]>=cutoff]
            # A short causal velocity history suppresses heading noise from
            # tiny inter-frame intervals. Pairwise angular rates use actual dt.
            estimates=[];minimum_span=c['turn_rate_history_s']*.4
            for index,(old_time,old) in enumerate(self._velocity_history):
                for new_time,new in self._velocity_history[index+1:]:
                    span=new_time-old_time
                    if span<minimum_span or min(np.linalg.norm(old),np.linalg.norm(new))<c['turn_min_speed_m_s']:continue
                    estimates.append(np.arctan2(old[0]*new[1]-old[1]*new[0],old@new)/span)
            if estimates:
                estimate=np.clip(np.median(estimates),-c['max_turn_rate_rad_s'],c['max_turn_rate_rad_s'])
                alpha=1-(1-c['turn_rate_smoothing'])**dt
                self.turn_rate_rad_s=float(np.clip((1-alpha)*self.turn_rate_rad_s+alpha*estimate,
                    -c['max_turn_rate_rad_s'],c['max_turn_rate_rad_s']))
            self._last_posterior_velocity=posterior_velocity
        self._last_observation_position=z.copy();self._time_since_observation=0.

    def shift_prediction(self,delta_position,delta_velocity,extra_covariance):
        """Apply a causal LOMO adjustment without introducing pseudo-measurement certainty."""
        dp=_vector(delta_position,'delta_position');dv=_vector(delta_velocity,'delta_velocity')
        extra=np.asarray(extra_covariance,float)
        if extra.shape==(3,3):
            matrix=np.zeros((9,9));matrix[:3,:3]=_covariance(extra,3,'extra covariance',0.)
        elif extra.shape==(9,9):matrix=_covariance(extra,9,'extra covariance',0.)
        else:raise ValueError('extra_covariance must be 3x3 or 9x9')
        self._states[:,:3]+=dp;self._states[:,3:6]+=dv
        for j in range(3):self._covariances[j]=_psd(self._covariances[j]+matrix,self.config['covariance_floor'])

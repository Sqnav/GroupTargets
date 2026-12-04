"""Causal association using visual 3D observations and ROI appearance, never GT."""
import numpy as np
from scipy.optimize import linear_sum_assignment


class Tracker:
    def __init__(self):
        self.tracks={};self.next_id=1;self.previous_time=None
        self.velocity_start_times=np.empty(0)
        self.velocity_end_times=np.empty(0)

    def update(self,positions,covariance,appearance,valid,time):
        if not np.isfinite(time):raise ValueError('Nonfinite physical time')
        if self.previous_time is not None and time<=self.previous_time:raise ValueError('Non-increasing physical time')
        self.previous_time=time
        n=len(positions);ids=np.zeros(n,dtype=np.int64);confidence=np.zeros(n);velocity=np.zeros((n,3));velocity_valid=np.zeros(n,bool)
        self.velocity_start_times=np.full(n,np.nan)
        self.velocity_end_times=np.full(n,np.nan)
        live=list(sorted(self.tracks));candidates=np.flatnonzero(valid)
        # Canonical observation ordering makes new IDs independent of detection ordering.
        candidates=sorted(candidates,key=lambda j:tuple(positions[j]))
        costs=np.full((len(live),len(candidates)),1e6)
        for a,tid in enumerate(live):
            t=self.tracks[tid];dt=time-t['time']
            prediction=t['position']+t['velocity']*dt
            for b,j in enumerate(candidates):
                delta=positions[j]-prediction
                cov=covariance[j]+t['covariance']+np.eye(3)*(3.*dt)**2
                distance=float(np.sqrt(max(0,delta@np.linalg.solve(cov,delta))))
                appearance_finite=np.isfinite(appearance[j]).all() and np.isfinite(t['appearance']).all()
                cosine=(float(appearance[j]@t['appearance']/max(np.linalg.norm(appearance[j])*np.linalg.norm(t['appearance']),1e-12))
                    if appearance_finite else 0.)
                if distance<=4 and np.linalg.norm(delta)<=max(15.,10.*dt):costs[a,b]=distance+.5*(1-np.clip(cosine,-1,1))
        assignment={}
        if costs.size:
            a,b=linear_sum_assignment(costs)
            assignment={candidates[j]:(live[i],i,j) for i,j in zip(a,b) if costs[i,j]<1e6}
        for j in candidates:
            if j in assignment:
                tid,a,b=assignment[j];old=self.tracks[tid];dt=time-old['time']
                self.velocity_start_times[j]=old['time'];self.velocity_end_times[j]=time
                alternatives=np.r_[np.delete(costs[a],b),np.delete(costs[:,b],a)]
                gap=max(0.,float(alternatives.min()-costs[a,b])) if len(alternatives) else 4.
                confidence[j]=float(np.exp(-costs[a,b]/4)*(1-np.exp(-min(gap,10.))))
                velocity[j]=(positions[j]-old['position'])/dt;velocity_valid[j]=confidence[j]>=.1
            else:
                tid=self.next_id;self.next_id+=1
            ids[j]=tid
            self.tracks[tid]=dict(position=positions[j].copy(),covariance=covariance[j].copy(),appearance=appearance[j].copy(),
                velocity=velocity[j].copy() if velocity_valid[j] else np.zeros(3),time=time,missed=0)
        for j in np.flatnonzero(~valid):ids[j]=self.next_id;self.next_id+=1
        observed=set(ids.tolist())
        for tid in list(self.tracks):
            if tid not in observed:
                self.tracks[tid]['missed']+=1
                if self.tracks[tid]['missed']>2:del self.tracks[tid]
        return ids,confidence,velocity,velocity_valid

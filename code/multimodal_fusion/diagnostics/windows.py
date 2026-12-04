"""Exact valid-bin overlap, including circular FFT seams and RD/AE masks."""
from functools import lru_cache
import numpy as np
from ..scripts.geometry import wrap_difference


class WindowGeometry:
    def __init__(self,axes,rd_valid,ae_valid):
        self.axes=axes;self.rd=np.asarray(rd_valid,bool);self.ae=np.asarray(ae_valid,bool)
        self.shape=tuple(len(a) for a in axes)

    @staticmethod
    def key(indices):
        return tuple(tuple(sorted(set(map(int,index)))) for index in indices)

    @lru_cache(maxsize=8192)
    def count(self,key):
        if any(not index for index in key):return 0
        r,d,u,v=key
        return int(self.rd[np.ix_(r,d)].sum())*int(self.ae[np.ix_(u,v)].sum())

    def intersect(self,a,b):
        return tuple(tuple(sorted(set(x)&set(y))) for x,y in zip(a,b))

    @lru_cache(maxsize=256)
    def cells(self,key):
        if not self.count(key):return np.empty(0,np.int32)
        r,d,u,v=[np.asarray(a,int) for a in key]
        rr,dd=np.nonzero(self.rd[np.ix_(r,d)]);uu,vv=np.nonzero(self.ae[np.ix_(u,v)])
        rd=r[rr]*self.shape[1]+d[dd];uv=u[uu]*self.shape[3]+v[vv]
        return np.sort((rd[:,None]*(self.shape[2]*self.shape[3])+uv[None,:]).ravel()).astype(np.int32)

    def from_query(self,entry):
        if not entry.get('valid') or 'window_indices' not in entry:return ((),(),(),())
        key=self.key(entry['window_indices'])
        for index,n in zip(key,self.shape):
            if index and (index[0]<0 or index[-1]>=n):raise ValueError('Query window index out of bounds')
        return key

    def around(self,q,half,full_doppler):
        if not np.isfinite(np.asarray(q)[[0,2,3]]).all() or not self.axes[0][0]<=q[0]<=self.axes[0][-1]:return ((),(),(),())
        if q[2]**2+q[3]**2>1+1e-10:return ((),(),(),())
        indices=[]
        for dimension,(value,width,axis) in enumerate(zip(q,half,self.axes)):
            if dimension==1 and full_doppler:indices.append(range(len(axis)));continue
            if not np.isfinite(value):return ((),(),(),())
            step=axis[1]-axis[0];distance=axis-value if dimension==0 else wrap_difference(axis,value,len(axis)*step)
            center=int(np.argmin(abs(distance)));index=np.arange(center-width,center+width+1)
            indices.append(index[(index>=0)&(index<len(axis))] if dimension==0 else index%len(axis))
        return self.key(indices)

    def analyze(self,entries,candidate_count=5):
        n=len(entries);k=len(entries[0]) if n else candidate_count
        keys=[self.from_query(entry) for row in entries for entry in row]
        unique=list(dict.fromkeys(keys));lookup={key:i for i,key in enumerate(unique)}
        sizes=np.asarray([self.count(key) for key in unique],np.int32)
        intersection=np.zeros((len(unique),len(unique)),np.int32)
        for i,a in enumerate(unique):
            for j in range(i,len(unique)):
                intersection[i,j]=intersection[j,i]=self.count(self.intersect(a,unique[j]))
        index=np.asarray([lookup[key] for key in keys],int)
        count=sizes[index];shared=intersection[np.ix_(index,index)]
        denominator=count[:,None]+count[None,:]-shared
        iou=np.divide(shared,denominator,out=np.full(shared.shape,np.nan),where=(count[:,None]>0)&(count[None,:]>0))
        effective=np.full((n,k),-1,np.int32);raw_unique=[];effective_unique=[];member_cells=[]
        for i in range(n):
            row=keys[i*k:(i+1)*k];groups={};parts=[]
            for j,key in enumerate(row):
                cells=self.cells(key)
                if len(cells):
                    effective[i,j]=groups.setdefault(cells.tobytes(),len(groups));parts.append(cells)
            raw_unique.append(len({key for key in row if self.count(key)}));effective_unique.append(len(groups))
            member_cells.append(np.unique(np.concatenate(parts)) if parts else np.empty(0,np.int32))
        member_iou=np.full((n,n),np.nan);member_shared=np.zeros((n,n),np.int32)
        for i,a in enumerate(member_cells):
            for j,b in enumerate(member_cells[i:],i):
                overlap=len(np.intersect1d(a,b,assume_unique=True))
                member_shared[i,j]=member_shared[j,i]=overlap
                if len(a) and len(b):member_iou[i,j]=member_iou[j,i]=overlap/(len(a)+len(b)-overlap)
        return dict(candidate_iou=iou.reshape(n,k,n,k),candidate_shared_bins=shared.reshape(n,k,n,k),
            candidate_bin_count=count.reshape(n,k),member_union_iou=member_iou,member_shared_bins=member_shared,
            member_union_bin_count=np.asarray([len(a) for a in member_cells]),effective_window_groups=effective,
            unique_raw_windows=np.asarray(raw_unique),unique_effective_windows=np.asarray(effective_unique)),keys

    def observer_overlap(self,keys,observer):
        size=self.count(observer);intersection=np.asarray([self.count(self.intersect(key,observer)) for key in keys],np.int32)
        counts=np.asarray([self.count(key) for key in keys])
        fraction=np.divide(intersection,counts,out=np.full(len(keys),np.nan),where=(counts>0)&(size>0))
        iou=np.divide(intersection,counts+size-intersection,out=np.full(len(keys),np.nan),where=(counts>0)&(size>0))
        return fraction,iou

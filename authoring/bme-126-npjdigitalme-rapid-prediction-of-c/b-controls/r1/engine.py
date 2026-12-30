import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import cdist
from scipy.special import expit

class Tissue:
    def __init__(self,c):
        self.c=c
        i,j=c['edges'].T
        v=c['xyz'][i]-c['xyz'][j]
        def part(t):
            q=np.eye(3)-.8*c['moment'][t]
            return np.sqrt(np.einsum('ei,eij,ej->e',v,q,v))[:,None]*c['fractions'][t]
        self.A=(part(i)+part(j))/1.5
        self.i,self.j=i,j
        n=len(c['xyz'])
        self.graph=csr_matrix((np.tile(np.arange(len(i)),2),(np.r_[i,j],np.r_[j,i])),shape=(n,n))
        self.order=self.graph.data.copy()
        self.graph=self.graph.astype(float)
        self.valid=[]
        for cost in c['cost']:
            cap,b,r=c['budget']
            ok=np.ones(len(c['modes']),bool)
            for dt,p in zip(c['cycle'],c['modes'].T):
                b=np.minimum(cap,b+r*dt)-cost*(1+1.5*p)
                ok &= b>=0
            self.valid.append(np.flatnonzero(ok))

    def set(self,d,g):
        self.w=self.A@(1/np.sqrt(d))
        self.g=self.c['fractions']@g
        return self

    def beat(self,src,h=0,lag=None):
        u=h*self.g
        self.graph.data[:]=(self.w*(1+.5*(u[self.i]+u[self.j])))[self.order]
        a=dijkstra(self.graph,indices=src)
        return 6+(a if lag is None else np.minimum(a[0],a[1]+lag))

    def update(self,h,t,dt):
        return .45*h+.55*expit((self.c['apd']+t-dt)/24)

    def rapid(self):
        c=self.c
        t=self.beat(c['probes'][1])
        h=0
        for dt,s in zip(c['gaps'],c['train']):
            h=self.update(h,t,dt)
            t=self.beat(s,h)
            yield t

    def plans(self,f):
        c=self.c
        root=self.beat(f)
        risk=np.full((len(c['leads']),len(c['modes'])),np.inf)
        fields={}
        for j,s in enumerate(c['leads']):
            cache={(): (root,0)}
            for k in self.valid[j]:
                key=()
                seq=[]
                for dt,p in zip(c['cycle'],c['modes'][k]):
                    t,h=cache[key]
                    key+=p,
                    if key not in cache:
                        h=self.update(h,t,dt)
                        cache[key]=(self.beat([f,s],h,c['delay'][j]*(1-.8*p)),h)
                    seq.append(cache[key][0])
                peak=np.max(seq,1)
                risk[j,k]=.6*peak.mean()+.4*peak.max()
                fields[j,k]=np.mean(seq,0)
        return root,risk,fields


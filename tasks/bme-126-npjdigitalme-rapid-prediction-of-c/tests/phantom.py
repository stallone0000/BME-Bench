import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import cdist
from scipy.special import expit
from projection import project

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

def generate(idx):
    r=np.random.default_rng(126910+idx)
    z=idx%4
    m=240
    n=28+2*z
    w,b,a=np.indices((2,14,n)).reshape(3,-1)
    N=len(w)
    theta=(a+.26*w+.19*(b%2))*2*np.pi/n+r.normal(0,.009,N)
    height=(b+.18*w+r.normal(0,.05,N))/14
    rad=(34+2*z)*np.sqrt(1-(.92-height)**2)+w*(9+z)
    x=np.stack([rad*np.cos(theta),rad*np.sin(theta)*(1-.06*z),height*(104+5*z)],1)
    x[:,0]+=height**2*(z-1)*6
    rot=(w-.5)*(1.45+.22*z)+.3*height
    fibers=np.stack([-np.sin(theta)*np.cos(rot),np.cos(theta)*np.cos(rot),np.sin(rot)],1)
    region=r.permutation(6)[np.floor((theta+.33*height)%(2*np.pi)*3/np.pi).astype(int)]
    perm=r.permutation(N)
    x,w,fibers,region=x[perm],w[perm],fibers[perm],region[perm]
    dist=cdist(x,x)
    near=dist.argsort(1)
    graph=np.zeros_like(dist,bool)
    graph[np.arange(N)[:,None],near[:,1:13+z]]=True
    edges=np.stack(np.where(np.triu(graph|graph.T,1)),1)
    r.shuffle(edges)
    edges[::2]=edges[::2,::-1]
    pairs=np.stack([np.repeat(np.arange(N),5),near[:,:5].ravel()])
    Q,F=project(*map(torch.from_numpy,(x,x+r.normal(0,.6,x.shape),fibers,np.eye(6)[region],pairs)),3.2)
    inside=r.permutation(np.flatnonzero(w==0))
    contacts=inside[:m]
    sites=inside[-8:]
    leads=r.choice(np.flatnonzero(w),12+z,replace=False)
    foci=r.choice(inside,60+10*z,replace=False)
    focus=r.choice(foci)
    route=np.stack([r.permutation(m)%8 for _ in range(6)],1)
    c=dict(xyz=x,edges=edges,moment=Q,fractions=F,contacts=contacts,leads=leads,
           probes=sites[:2],train=sites[2:],foci=foci,route=route,
           gaps=r.uniform(230,258+4*z,6),apd=r.uniform(245-z*3,270,N),
           delay=r.uniform(3,12,len(leads)),cycle=r.uniform(230,320+25*z,5),
           modes=np.vstack([np.zeros(5,int),np.eye(5,dtype=int)[[4,1,3]],[1,0,0,1,0]]),
           cost=r.uniform(.93,1.18,len(leads)),budget=np.array([4.8,4.2,.0016]))
    d=r.uniform(.37-.04*z,1.13+.09*z,6)
    g=r.uniform(.09,.70+.03*z,6)
    p=Tissue(c).set(d,g)
    rest=p.beat(np.r_[focus,c['probes']])[:,contacts].T
    rapid=np.array(list(p.rapid()))
    cov=.72*np.exp(-dist[np.ix_(contacts,contacts)]**2/200)+.28*np.eye(m)
    offset=(4+z)*np.linalg.cholesky(cov)@r.normal(size=m)
    skew=r.normal(0,3.5,(6,8))
    skew-=skew.mean(1,keepdims=True)
    noise=np.where(r.random(route.shape)<.16,r.uniform(-24,24,route.shape),r.normal(0,.85,route.shape))
    c['telemetry']=rapid[:,contacts].T+offset[:,None]+skew[np.arange(6),route]+noise
    delta=r.uniform(2.2,19,(m,3,3))*np.where(r.random((m,3,3))<[.2,.45,.65,.8][z],1,-1)
    drop=r.random(rest.shape)<.1+.005*z
    delta[:,:,0]=np.where(drop,delta[:,:,0],r.normal(0,.9+.01*z,rest.shape))
    ranks=np.where(drop,-1,(delta<delta[:,:,:1]).sum(2))
    c['picks']=np.sort(delta,2)+(rest+offset[:,None])[:,:,None]
    return c,(focus,d,g,rapid,offset,skew,ranks)

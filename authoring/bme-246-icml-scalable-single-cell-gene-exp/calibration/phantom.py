import torch
import numpy as np
from panel import profiles, checkpoint

# depth, missing, lineage/response/ambient refresh, bias sd, spike, soup skew, fraction scale, responsive
cases = [
 (22,24,.18,.16,.10,.38, 4,.7,1.,.51),
 (16,16,.06,.10,.07,.44, 3,.5,.9,.62),
 (28,31,.18,.17,.14,.48, 2,.8,1.,.55),
 (26,22,.08,.19,.06,.42, 3,.4,1.,.47),
 (24,18,.20,.08,.12,.54, 2,.6,1.,.52),
 (27,26,.22,.17,.19,.32, 7,.7,1.1,.42),
 (19,20,.09,.13,.06,.50, 1,.7,1.1,.64),
 (24,26,.11,.18,.08,.31, 4,.8,.8,.35),
 (29,32,.15,.18,.11,.52, 2,.5,1.,.70),
 (21,22,.16,.16,.11,.38, 6,.8,.9,.53),
 (25,24,.21,.17,.08,.45, 2,.6,1.15,.58),
 (20,28,.08,.09,.16,.50, 1,.4,.85,.45),
]
def generate(seed, k, replicate):
    D,M,l,r,a,sd,E,skew,scale,active = cases[k]
    D *= 3.4
    cal=np.random.default_rng([9153,k,replicate])
    design=np.random.default_rng([2823,k,replicate])
    rng=np.random.default_rng([seed,k,replicate])
    model=int(cal.integers(1<<30))
    genes=torch.tensor(np.random.default_rng([1729,k,replicate]).permutation(96)+1)
    p,t=profiles(*checkpoint(model),genes)
    p,t=p.numpy(), t[0].numpy()
    grid=rng.permutation(96*96).reshape(96,96)
    n=grid.size
    paths=np.stack([grid.reshape(-1,48),grid.T.reshape(-1,48),
                    rng.permutation(n).reshape(-1,48)])
    def draw(path, freq, prob):
        renew=rng.random(path.shape)<freq*rng.uniform(.55,1.45,(len(path),1))
        renew[:,0]=True
        idx=np.maximum.accumulate(np.where(renew.ravel(),np.arange(n),0))
        u=np.empty(n,dtype=int)
        u[path.ravel()]=rng.choice(len(prob),n,p=prob)[idx]
        return u
    u=design.uniform(.35,.65)
    line=draw(paths[0],l,design.permutation([.32,.26,.20,.15,.07]))
    resp=draw(paths[1],r,[1-active,active*u,active*(1-u)])
    # Ambient RNA load follows acquisition segments, with droplet jitter.
    values=np.r_[design.uniform(.02,.12,8),design.uniform(.2,.34,8),design.uniform(.43,.54,8)]*scale
    f=values[draw(paths[2],a,np.full(24,1/24))]
    f=np.clip(f+rng.normal(0,.028,n),0,.66)
    s=3*line+resp
    bg=skew*p[cal.integers(15)]+(1-skew)*p.mean(0)
    bg*=np.exp(cal.normal(0,.6,96))
    bg/=bg.sum()
    gain=np.exp(cal.normal(0,sd,96))
    spike=rng.poisson(E*gain)
    d=D*rng.choice([.55,1.,1.6],n,p=[.3,.45,.25])
    mu=d[:,None]*gain*((1-f[:,None])*p[s]+f[:,None]*bg)
    x=rng.negative_binomial(t,t/(t+mu))
    mask=cal.permutation(96)[:M]
    x[:,mask]=-1
    return (model, genes,dict(counts=torch.tensor(x),depth=torch.tensor(d),ambient=torch.tensor(bg),
                 exposure=float(E),spike=torch.tensor(spike),paths=torch.tensor(paths))), (s,f,p,mask)

def metrics(w,h,truth,paths):
    s,f,p,m=truth
    y=w.reshape(-1,5,3)
    lineage=((y.sum(2)-np.eye(5)[s//3])**2).sum(1)
    resp=((y.sum(1)-np.eye(3)[s%3])**2).sum(1)
    pred=w@p[:,m]
    held=((pred**.5-p[s][:,m]**.5)**2).sum(1)*.5
    edge=np.zeros(len(s),bool)
    for path,y in zip(paths,[s//3,s%3]):
        jump=np.diff(y[path],axis=1)!=0
        edge[path[:,:-1][jump]]=True
        edge[path[:,1:][jump]]=True
    return np.array([lineage.mean()/2,resp[s%3!=0].mean()/2,resp[s%3==0].mean()/2,
                    np.sqrt(((h-f)**2).mean()),1e6*held.mean()/len(m),1e6*held[edge].mean()/len(m)])

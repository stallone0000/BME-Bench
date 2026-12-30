"""Private calibrated devices, fresh patient episodes."""
import numpy as np
from beats import beats

# target, channel list, telemetry noise, memory, dropout attenuation, slip, burst level
REGIMES = [
    (2,[0],      .173,.35,.36,2,1.2),
    (0,[2],      .165,.54,.48,3,1.3),
    (1,[0,2],    .225,.45,.34,2,1.5),
    (2,[1],      .140,.58,.28,2,1.2),
    (0,[1,2],    .208,.33,.30,3,1.4),
    (1,[2],      .158,.48,.46,2,1.5),
    (2,[0,2],    .218,.56,.38,3,1.2),
    (1,[1],      .151,.39,.23,3,1.6),
    (0,[0,1,2],  .258,.53,.30,2,1.6),
    (1,[0,1,2],  .239,.41,.25,3,1.2),
    (0,[0],      .158,.59,.27,2,1.3),
    (2,[0,1,2],  .235,.39,.36,2,1.7),
]

def norm(x):
    return x/x.sum(axis=-1,keepdims=True)

def draw(r,p):
    return (r.random(p.shape[:-1])[...,None]>np.cumsum(p,axis=-1)).sum(axis=-1)

def instrument(i):
    target,channels,sd,rho,drop,slip,burst=REGIMES[i]
    rng=np.random.default_rng(31174+57*i)
    K,D,G,L,P,H=12,4,3,64,4,5
    C=len(channels)
    atlas=beats(rng,K)
    clean=atlas[:,channels].astype(float)
    gap=np.zeros(L,bool)
    if target in channels:
        start=[4,18,20,15,13,6][i-6]
        gap[start:start+26]=True
        clean[:,channels.index(target),gap]=0
    # Pressure and contact modes last multiple beats. Rates change within episodes.
    init=norm(rng.uniform(.6,1.4,K))
    cardio=rng.uniform(.1,1,(P,K,K))
    for p in range(P):
        cardio[p]+=np.eye(K)*[8,17,4,10][p]
        cardio[p]+=np.roll(np.eye(K),1+p,1)*5
    cardio=norm(cardio)
    entry=np.array([.43,.22,.14,.21])
    change=norm(rng.uniform(.25,1,(P,D,D))*(1-np.eye(D)))
    hazard=np.clip(np.array([.04,.19,.38,.66,1.])[None,None,:]*rng.uniform(.5,1.6,(P,D,1)),0,1)
    hazard[:,:,-1]=1
    prior=np.array([.26,.42,.32])
    gain=np.array([.78,1.,1.21])[:,None,None]*np.array([1.,.77,drop,1.05])[None,:,None]*rng.uniform(.91,1.09,(G,D,C))
    delay=(np.array([-2,0,2])[:,None,None]+np.array([0,slip,-slip,1])[None,:,None]+rng.integers(-1,2,(G,D,C)))
    tap=np.clip(rho+rng.uniform(-.14,.14,(P,D)),.14,.74)
    # Staggered box exposures, with a different commutator phase on each input.
    index=np.arange(16)*4+rng.integers(0,3,(P,C,1))
    burstprob=rng.uniform(.05,.30,(P,D))
    burstprob[:,2]=.65
    cov=np.empty((P,2,C*16,C*16))
    for p in range(P):
        t=index[p].flatten()/64
        for u in range(2):
            v=rng.uniform(.72,1.28,C*16)*sd*(1+u*.65)
            drift=np.column_stack([np.ones_like(t),np.sin(2*np.pi*t),np.cos(2*np.pi*t),
                      np.sin(2*np.pi*(4+i%4)*t),np.sin(2*np.pi*13*t)])
            drift*=rng.normal(size=(C,5)).repeat(16,0)*sd*(.65+u*burst)
            cov[p,u]=np.diag(v**2)+drift@drift.T
    probe=rng.standard_normal((4,L)).astype('f')
    return dict(target=target,channels=np.array(channels),atlas=clean,gap=gap,probe=probe,
                init=init,cardio=cardio,entry=entry,change=change,hazard=hazard,
                prior=prior,gain=gain,delay=delay,tap=tap,index=index,
                burstprob=burstprob,cov=cov),atlas[:,target].astype(float)

def simulate(i,seed,B=1024,T=16):
    a,truth=instrument(i)
    r=np.random.default_rng([seed,i])
    pick=lambda name: draw(r,np.broadcast_to(a[name],(B,len(a[name]))))
    g,k,d=map(pick,['prior','init','entry'])
    age=np.zeros(B,int)
    C=len(a['channels'])
    states=np.empty((B,T),int)
    y=np.empty((B,T,C*16))
    lat=np.zeros((B,C,64))
    c=np.arange(C)
    for t in range(T):
        p=t%4
        if t:
            k=draw(r,a['cardio'][p,k])
            leave=r.random(B)<a['hazard'][p,d,age]
            d=np.where(leave,draw(r,a['change'][p,d]),d)
            age=np.where(leave,0,age+1)
        states[:,t]=k
        x=np.arange(64)-a['delay'][g,d,:,None]
        z=a['atlas'][k[:,None,None],c[None,:,None],x.clip(0,63)]
        z*=((x>=0)&(x<64))*a['gain'][g,d,:,None]
        frac=a['tap'][p,d,None,None] if t else 0.
        buf=(1-frac)*z+frac*lat
        lat=z
        u=r.random(B)<a['burstprob'][p,d]
        noise=r.normal(size=(B,16*C))
        for m in range(2):
            noise[u==m]=noise[u==m]@np.linalg.cholesky(a['cov'][p,m]).T
        q=a['index'][p]
        y[:,t]=noise+(.5*(buf[:,c[:,None],q]+buf[:,c[:,None],q+1])).reshape(B,-1)
    return dict(a,y=y),states,truth

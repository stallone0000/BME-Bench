"""Offline repeated RSVP acquisition."""
import numpy as np
from scipy.signal import lfilter

# ISI, rho, common field, ocular, alpha, missing leads, slip, spatial tilt, target scatter
PROFILES = [
    (40,.72,.45,18,3,1,.24,.0,.12),
    (22,.84,.60,25,3,1,.45,.1,.15),
    (30,.93,.74,30,6,2,.10,.3,.10),
    (34,.79,.67,80,5,2,.36,.4,.19),
    (26,.89,.73,20,14,2,.32,.2,.15),
    (38,.69,.50,50,3,4,.20,.6,.16),
    (32,.75,.78,26,6,1,.60,.8,.13),
    (21,.80,.63,38,6,2,.16,.5,.21),
    (28,.91,.82,40,7,3,.41,.2,.09),
    (36,.85,.57,72,9,3,.53,.7,.17),
    (24,.77,.70,46,10,2,.30,.9,.14),
    (29,.87,.60,60,8,2,.07,.4,.20),
]

def generate(k, seed, n=320):
    isi,rho,common,blink,alpha,bad,stay,tilt,scatter=PROFILES[k]
    r,j,d,c=6,6,8,12
    length=200+40+(j-1)*isi
    # Scalp locations, projected left to right, posterior to anterior
    xy=np.array([(x,y) for y in (0.,.27,.58,1.) for x in (-.55,0,.55)])
    x,y=xy.T
    def field(x0,y0,w):
        return np.exp(-((x-x0)**2+(y-y0)**2)/(2*w*w))
    t=np.arange(200)/200
    def bump(mu,sd):
        return np.exp(-.5*((t-mu)/sd)**2)
    def response(i):
        shift=.005*(i%3)+.009*tilt
        a=field(.52*np.sin(i*2.4+tilt),.07+.08*(i%4),.32)
        b=field(-.5*np.sin(i*2.4+tilt),.32+.05*(i%5),.38)
        p=bump(.085+shift+.012*(i%4),.014)-1.25*bump(.145+.017*(i%5),.024)
        q=bump(.235+.026*i,.032)-.63*bump(.32+.02*i,.054)
        return a[:,None]*p+(-1)**i*b[:,None]*q
    h=np.stack([response(i) for i in range(d)])
    # Fixed energy in the calibrated noise metric before censoring.
    dist=((xy[:,None]-xy)**2).sum(-1)
    cov=(1-common)*np.eye(c)+common*np.exp(-dist/.37)
    color=np.linalg.cholesky(cov)
    w=h.copy()
    w[:,:,1:]-=rho*h[:,:,:-1]
    w=np.linalg.inv(color)@w
    h*= ([1.22,1.19,1.25,1.25,1.25,1.30,1.10,1.35,1.21,1.18,1.31,1.27][k]/np.linalg.norm(w,axis=(1,2)))[:,None,None]
    # Smooth topographic changes and lead losses differ between runs.
    equipment=np.random.default_rng(np.random.SeedSequence([631199,k]))
    gain=equipment.uniform(.79,1.21,(r,c))
    live=np.ones((r,c),bool)
    for i in range(r):
        live[i,equipment.choice(c,bad,replace=False)]=False
    clock=np.arange(length)/200
    rng=np.random.default_rng(np.random.SeedSequence([seed,k], spawn_key=(1,)))
    nuisance=[]
    for i in range(r):
        f=9+rng.uniform(0,3)
        eyes=field(rng.uniform(-.35,.35),1.,.43)
        blink_at=rng.uniform(.21,clock[-1]-.3)
        waves=[blink*eyes[:,None]*np.exp(-.5*((clock-blink_at)/.067)**2)]
        for phase in (0,np.pi/2):
            waves.extend([alpha*field(.1,.1,.5)[:,None]*np.sin(2*np.pi*f*clock+phase),
                          (1+k%3)*np.ones((c,1))*np.sin(100*np.pi*clock+phase)])
        for v in (np.ones(length),np.linspace(-1,1,length)):
            waves.extend(7*np.eye(c)[:,:,None]*v)
        nuisance.append(waves)
    nuisance=np.array(nuisance)
    transition=np.empty((r-1,j,j))
    for i in range(r-1):
        dis=np.arange(j)[:,None]-np.arange(j)[None,:]
        m=np.exp(-abs(dis+rng.uniform(-1.,1.)) / (1.2+tilt))
        transition[i]=(1-stay)*(.6/j+.4*m/m.sum(1,keepdims=True))+stay*np.eye(j)
    initial=rng.uniform(.5,1.5,j)
    initial/=initial.sum()
    tag=np.empty((n,r),int)
    tag[:,0]=rng.choice(j,n,p=initial)
    for i in range(1,r):
        tag[:,i]=(rng.random((n,1))>transition[i-1,tag[:,i-1]].cumsum(1)).sum(1)
    e=rng.normal(size=(n,d))
    draws=rng.normal(size=(n,r,j,d))
    draws[np.arange(n)[:,None],np.arange(r),tag]=np.sqrt(1-scatter**2)*e[:,None]+scatter*rng.normal(size=(n,r,d))
    design=np.zeros((j,d,c,length))
    for i in range(j):
        design[i,:,:,40+isi*i:240+isi*i]=h
    eeg=np.empty((r,n,c,length),np.float32)
    for i in range(r):
        src=(draws[:,i].reshape(n,-1)@design.reshape(j*d,-1)).reshape(n,c,length)
        nuisance_draw=rng.normal(size=(n,len(waves)))@nuisance[i].reshape(len(waves),-1)
        innovations=color@rng.normal(size=(n,c,length))
        innovations[:,:,0]/=np.sqrt(1-rho**2)
        eeg[i]=gain[i,:,None]*src+nuisance_draw.reshape(src.shape)+lfilter([1],[1,-rho],innovations)
        eeg[i,:,~live[i]]=0
    return dict(eeg=eeg,live=live,h=h,gain=gain,nuisance=nuisance,cov=cov,rho=rho,
                initial=initial,transition=transition,isi=isi,scatter=scatter), e, tag

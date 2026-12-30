import numpy as np
from scipy.ndimage import convolve1d
from geometry import setup

REGIMES = ['spectrum','persistence','dropout','sparse']
# n, bins, baseline and contrast views, response, pitch
PLAN = [(48,61,40,32,.14,.91),(56,79,39,30,.17,.84),(64,91,40,29,.20,.87),
        (48,73,38,28,.16,.79),(56,85,40,32,.19,.8),(64,95,39,31,.21,.81),
        (48,69,39,31,.15,.84),(56,81,40,29,.18,.86),(64,99,40,30,.20,.78),
        (48,77,36,18,.16,.7),(56,89,37,22,.19,.75),(72,109,40,26,.21,.76)]

def linear(p,d):
    out=.56*p
    out[...,1:]+=(.22-.5*d[...,None])*p[...,:-1]
    out[...,:-1]+=(.22+.5*d[...,None])*p[...,1:]
    return out

def project(a,x):
    return np.stack([m@f.ravel() for m,f in zip(a['rays'],x)]).reshape(a['y'].shape)

def replay(a,x,d,c,m):
    p=project(a,x)
    l=linear(p,d)
    u=np.diff(np.pad(p,((0,0),(0,0),(1,1))),n=1,axis=-1)
    u=(u[...,1:]+u[...,:-1])*.5
    h=np.empty_like(l)
    v=np.empty_like(l)
    w=a['fraction']
    r=a['retention'][:,None]
    for j in range(l.shape[1]):
        for s in range(2):
            i=a['fluence'][s,j]
            t=a['soft'][s,j]
            low=i*t*np.exp(-.036*l[s,j])
            high=i*(1-t)*np.exp(-.018*l[s,j])
            f=(1-w.sum())*(low+high)+w@m
            h[s,j]=-np.log(f/i)/.026+c/i
            v[s,j]=(1-w.sum())*(.036*low+.018*high)*u[s,j]/(.026*f)
            m=r*m+(1-r)*(low+high)
    return h,m,v

def tissue(g,n,k):
    y,x=(np.indices((n,n))-(n-1)/2)/n
    dx,dy=g.uniform(-.024,.024,2)
    pair=[]
    for s in range(2):
        def oval(cx,cy,rx,ry):
            return ((x-dx-cx)/rx)**2+((y-dy-cy)/ry)**2<=1
        body=oval(0,0,.418,.356+.001*s)
        z=body*.91
        z[oval(0,0,.397,.331)]=1.025
        z[oval(-.172,-.05,.132,.17)]=.34+.014*s
        z[oval(.162,-.07,.117,.156)]=.39
        z[oval(0,.19,.072,.086)]=1.61
        z[oval(0,.19,.044,.057)]=1.09
        z[oval(.084,.114,.034,.036)]=1.14
        z[oval(-.112,.184,.054,.035)]=1.08+.012*s
        z+=body*g.normal(0,.00036,z.shape)
        delta=oval(.084,.114,.034,.036)*(.143-.017*s)
        if s==k%2:
            delta-=.086*oval(-.112,.184,.031,.025)
        pair.append([z,z+delta])
    return np.array(pair).swapaxes(0,1)

def exam(k):
    n,b,v0,v1,h,pitch=PLAN[k]
    g=np.random.default_rng(39174652+k)
    regime=k//3
    c=g.uniform(-.69,.69,b)
    c[[1,-2]]=[1.5,-1.5]
    m=np.ones((2,b))
    latent=tissue(g,n,k)
    for epoch,V in enumerate((v0,v1)):
        shape=(2,V,b)
        angles=g.uniform(-1,2,(2,1))+2*np.pi*(np.arange(V)+g.uniform(-.24,.24,(2,V)))/V
        a=setup(dict(n=n,epoch=epoch,radius=n*g.uniform(1.6,3.9),pitch=pitch+.01*epoch,
            spread=h,angle=angles,y=np.zeros(shape),fluence=g.uniform(.65,1.35,(2,V)),
            soft=g.uniform(.1,.9,(2,V)) if regime==0 else g.uniform(.32,.82,(2,V)),
            fraction=np.array([.14,.16] if regime==1 else [.065,.085]),
            retention=np.array([.63,.97] if regime==1 else [.24,.83])))
        kernel=[h,1-2*h,h]
        x=convolve1d(convolve1d(latent[epoch],kernel,-1),kernel,-2)*a['mask']
        d=g.uniform(-.36,.36,(2,V))
        d[:,0]=[-.4,.4]
        H,m,v=replay(a,x,d,c,m)
        def sigma(z):
            return .0038+.0016*np.clip(z/n,0,1)
        locked=np.zeros_like(d,bool)
        for s in range(2):
            locked[s,g.choice(V,3 if regime==2 else 1,replace=False)]=True
        for attempt in range(1000):
            z=g.random(shape)
            invalid=(z<(.063 if regime==2 else .022))|locked[...,None]
            spikes=(~invalid)&(z<(.088 if regime==2 else .037))
            ordinary=~(invalid|spikes)
            if (ordinary.mean(1).min()>=.65 and ordinary.mean(2)[~locked].min()>=.85
                and np.linalg.norm(ordinary*v/sigma(H),axis=-1)[~locked].min()>=700):
                break
        else:
            raise ValueError(('coverage',k,epoch))
        y=H+g.normal(size=shape)*sigma(H)
        y[spikes]+=g.choice([-1,1],spikes.sum())*g.uniform(.25,1.8,spikes.sum())
        y[invalid]=0
        a.update(y=y,valid=~invalid,sigma=sigma(y),
                 encoder=np.where(locked,d,np.clip(d+g.normal(0,.095,d.shape),-.4,.4)))
        yield a,x,d,c,H

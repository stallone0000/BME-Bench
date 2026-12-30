import numpy as np
from scipy.ndimage import convolve1d
from geometry import setup

regimes = ['spectrum','persistence','dropout','drift']


def project(q, x):
    return np.stack([m @ f.ravel() for m,f in zip(q['rays'],x)]).reshape(q['y'].shape)


def response(p,d):
    a = np.pad(p, ((0,0),(0,0),(1,1)))
    return .56*p + (.22-d[...,None]/2)*a[...,:-2] + (.22+d[...,None]/2)*a[...,2:]


def readout(q,x,d,b,state):
    p = project(q,x)
    lines = response(p,d)
    slope = response(p,np.ones_like(d))-response(p,np.zeros_like(d))
    w = q['fraction']
    r = q['retention'][:,None]
    h,grad = np.empty_like(p),np.empty_like(p)
    for j,i in np.ndindex(d.shape[::-1]):
        I,a = q['fluence'][i,j],q['soft'][i,j]
        low = I*a*np.exp(-.036*lines[i,j])
        high = I*(1-a)*np.exp(-.018*lines[i,j])
        f = (1-w.sum())*(low+high)+w@state
        h[i,j] = -np.log(f/I)/.026+b/I
        grad[i,j] = (1-w.sum())*(.036*low+.018*high)*slope[i,j]/(.026*f)
        state = r*state+(1-r)*(low+high)
    return h,state,grad


def phantom(rng,n,h,k):
    y,x = (np.indices((n,n))-(n-1)/2)/n
    u = rng.uniform(-.38,.38)
    x,y = x*np.cos(u)-y*np.sin(u),y*np.cos(u)+x*np.sin(u)
    out = np.zeros((2,2,n,n))
    texture = rng.normal(0,.0004,(n,n))
    for s in range(2):
        def oval(cx,cy,a,b):
            return ((x-cx)/a)**2+((y-cy)/b)**2 <= 1
        body = oval(.01*s,0,.375,.423)
        z = body*(rng.uniform(.96,1.04)+texture)
        z[body & ~oval(.01*s,0,.35,.40)] += .26
        z[oval(-.14,.035,.127,.19-.009*s)] -= .46
        z[oval(.126,-.094,.132,.102)] += .086
        z[oval(.04,.245,.062,.051)] += .55
        z[oval(-.175,.09,.033,.041)] += .115
        out[0,s] = z
        if k==0 or k==s+1:
            z[oval(.154+.013*s,-.08,.048,.039)] += [.108,.16,-.085][k]
        z[oval(-.055,-.22,.029,.044)] += .052
        out[1,s] = z
    for ax in (-1,-2):
        out = convolve1d(out,[h,1-2*h,h],axis=ax,mode='reflect')
    return out


def examination(g,k):
    rng = np.random.default_rng(603710+17*g+k)
    n = [48,48,56][k]
    B = [79,83,91][k]
    spread = [.19,.17,.21][k]
    X = phantom(rng,n,spread,k)
    C = rng.normal(0,.17,B).clip(-.6,.6)
    C[3::13] = rng.choice([-1.,1.],len(C[3::13]))*(1.5 if g==3 else .75)
    state = np.ones((2,B))
    for e,V in enumerate((40, [35,32,36][k])):
        shape = (2,V,B)
        angles = (rng.uniform(-2,3,(2,1))+(np.arange(V)+rng.uniform(-.23,.23,(2,V)))*2*np.pi/V)
        drift = (.24*np.sin(angles*3)+rng.normal(0,.19 if g==3 else .055,(2,V))).clip(-.4,.4)
        valid = np.ones(shape,bool)
        spikes = np.zeros(shape,bool)
        locked = np.zeros((2,V),bool)
        for i in range(2):
            locked[i,rng.choice(V,3 if g==2 else 1,replace=False)] = True
        valid[locked] = False
        for i,j in zip(*np.where(~locked)):
            idx = rng.choice(B,7 if g==2 else 3,replace=False)
            valid[i,j,idx[1:]] = False
            spikes[i,j,idx[0]] = True
        ordinary = valid & ~spikes
        assert ordinary.sum(1).min()>=.65*V and ordinary.sum(2)[~locked].min()>=.85*B
        encoder = (drift+rng.normal(0,.095,(2,V))).clip(-.4,.4)
        encoder[locked] = drift[locked]
        alt = (-1.)**np.indices((2,V)).sum(0)
        q = setup(dict(n=n,angle=angles,radius=n*[1.65,3.8,2.3][k],
            pitch=.72+.035*e,spread=spread,y=np.zeros(shape),valid=valid,encoder=encoder,
            epoch=e,fluence=1+(.35*alt if g==0 else .22*np.cos(angles*5)),
            soft=np.where(alt>0,.9,.1) if g==0 else .56+.27*np.sin(angles*4),
            retention=np.array([0.,.97] if g==1 else [.31,.81]),
            fraction=np.array([.17,.13] if g==1 else [.075,.055])))
        H,state,grad = readout(q,X[e],drift,C,state)
        def noise(z):
            return .0038+.0016*np.clip(z/n,0,1)
        info = np.linalg.norm(grad*ordinary/noise(H),axis=2)[~locked].min()
        assert info>=700,info
        obs = H+rng.normal(size=shape)*noise(H)
        obs[spikes] += rng.uniform(.25,1.8,spikes.sum())*rng.choice([-1,1],spikes.sum())
        q['y'] = np.where(valid,obs,0.)
        q['sigma'] = noise(q['y'])
        yield q,X[e],drift,C,H

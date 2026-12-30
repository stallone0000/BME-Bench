import numpy as np
from scipy.ndimage import convolve1d
from geometry import setup

REGIMES = ['spectral','persistence','sparse','drift']
FAMILIES = ['focal uptake','paired washout','thin rim','slow tail','pulse alternation',
            'locked transition','angular jitter','section dropout','clustered defects',
            'clipping','reversals','mixed response']


def linear(a, x, d, transpose=False):
    def ray(y):
        return np.stack([m @ f.ravel() for m,f in zip(a['rays'],y)]).reshape(a['y'].shape)
    p = x if transpose else ray(x)
    q = .56*p
    lo,hi = .22-d[...,None]/2,.22+d[...,None]/2
    if transpose:
        q[...,1:] += hi*p[...,:-1]
        q[...,:-1] += lo*p[...,1:]
        return np.stack([(m.T @ f.ravel()).reshape(a['mask'].shape)
                         for m,f in zip(a['rays'],q)])
    q[...,1:] += lo*p[...,:-1]
    q[...,:-1] += hi*p[...,1:]
    return q


def replay(a,x,d,c,memory,check=False):
    l = linear(a,x,d)
    I,soft = (a[k][...,None] for k in ('fluence','soft'))
    low = I*soft*np.exp(-.036*l)
    high = I*(1-soft)*np.exp(-.018*l)
    w,r = a['fraction'],a['retention'][:,None]
    F = np.empty_like(l)
    for j in range(l.shape[1]):
        for s in range(2):
            p = low[s,j]+high[s,j]
            F[s,j] = (1-w.sum())*p+w@memory
            memory = r*memory+(1-r)*p
    H = -np.log(F/I)/.026+c/I
    if check:
        P = np.stack([m@f.ravel() for m,f in zip(a['rays'],x)]).reshape(l.shape)
        u = np.diff(np.pad(P,((0,0),(0,0),(1,1))),axis=-1)
        v = .5*(u[...,:-1]+u[...,1:])*(1-w.sum())*(.036*low+.018*high)/(.026*F)
        return H,memory,v
    return H,memory


def anatomy(i,n,h,rng):
    y,x = (np.indices((n,n))-(n-1)/2)/n
    t = rng.uniform(-.45,.45)
    x,y = x*np.cos(t)+y*np.sin(t),y*np.cos(t)-x*np.sin(t)
    tissue = []
    for s in range(2):
        rho = np.hypot((x-.006*s)/.397,(y+.004*s)/.348)
        z = (rho<1)*(.99+.035*(rho>(.93 if i!=2 else .97)))
        z[np.hypot(x+.13,y+.06-.008*s)<.107] = .79+.01*s
        z[np.hypot(x-.13,y-.08)<.083] = 1.21-.025*s
        z[np.hypot(x+.04,y-.19)<.04] = 1.39
        z += (rho<.93)*rng.normal(0,.00026,z.shape)
        tissue.append(z)
    base = np.array(tissue)
    post = base.copy()
    for s in range(1+(i%3!=0)):
        post[s][np.hypot(x-.10+.012*s,y+.137)<.045+.008*(i%3)] += (-.09 if i%2 else .125)
    k = [h,1-2*h,h]
    return convolve1d(convolve1d(np.array([base,post]),k,axis=-1),k,axis=-2)


def exam(i):
    rng = np.random.default_rng(843444617+i)
    n = 56 if i in (3,10) else 48
    b = [93,101,109][i%3]
    h = [.17,.19,.15][i%3]
    X = anatomy(i,n,h,rng)
    C = rng.uniform(-.55,.55,b)
    C[b//3] = 1.5 if i%2 else -1.5
    w = np.array([[.045,.055],[.11,.14],[.05,.07],[.09,.065]][i//3])
    r = np.array([0 if i==4 else .27,.97 if i==3 else .84])
    M = np.ones((2,b))
    for e in range(2):
        v = (40-i%2, [35,36,34,36,35,34,29,31,30,36,35,34][i])[e]
        shape = (2,v,b)
        angle = (np.arange(v)+rng.uniform(-.19 if i==6 else -.09,.09,(2,v)))*2*np.pi/v
        angle += rng.uniform(5,7,(2,1))
        D = rng.uniform(-.29,.29,(2,v))
        if i==9:
            D[:,::4] = .4
        if i==10:
            D = np.sign(np.cos(3*angle))*.32
        enc = np.clip(D+rng.normal(0,.095,D.shape),-.4,.4)
        locked = np.zeros_like(D,bool)
        locked[i%2, -1 if e==0 else 0] = True
        if i==7:
            locked[1,5:8] = True
        enc[locked] = D[locked]
        valid = rng.random(shape)>.014
        valid[locked] = False
        if i==8:
            valid[:,4:8,28:33] = False
        spikes = (rng.random(shape)<.006)&valid
        ordinary = valid & ~spikes
        assert ordinary.mean(2)[~locked].min()>=.85 and ordinary.mean(1).min()>=.65
        I = rng.uniform(.74,1.32,D.shape)
        if i==4:
            I[0],I[1] = .65,1.35
        soft = rng.uniform(.34,.88,D.shape)
        if i<3:
            soft[:,::3] = .1
            soft[:,1::3] = .9
        a = setup(dict(n=n,angle=angle,radius=n*(2.15+.33*(i%3)+.07*e),
                       pitch=.7+.026*(i%3),spread=h,y=np.zeros(shape),valid=valid,
                       encoder=enc,epoch=e,fluence=I,soft=soft,retention=r,fraction=w))
        def noise(q):
            return .0038+.0016*np.clip(q/n,0,1)
        H,M,der = replay(a,X[e],D,C,M,True)
        assert np.linalg.norm(der*ordinary/noise(H),axis=-1)[~locked].min()>=700
        y = H+rng.normal(size=shape)*noise(H)
        y[spikes] += rng.choice([-1,1],spikes.sum())*rng.uniform(.25,1.8,spikes.sum())
        a['y'] = y*valid
        a['sigma'] = noise(a['y'])
        yield a,X[e],D,C,H

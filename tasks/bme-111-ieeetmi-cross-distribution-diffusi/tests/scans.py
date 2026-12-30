import numpy as np
from scipy.ndimage import convolve1d
from geometry import setup

# Four acquisition regimes, each with three independent anatomy/trajectory pairs.
REGIMES = ('spectral', 'persistence', 'dropout', 'angular')
CONFIG = [
    # N, B, views, spread, pitch, slow decay, fast/slow weights
    (48,79,40,28,.12,.80,.81,.05,.04),
    (56,89,39,26,.16,.78,.90,.09,.07),
    (64,99,40,30,.18,.78,.88,.08,.06),
    (48,81,38,25,.10,.73,.97,.14,.16),
    (56,91,40,28,.17,.76,.94,.19,.09),
    (64,101,40,32,.20,.76,.96,.11,.17),
    (48,75,39,26,.14,.79,.85,.05,.09),
    (56,93,40,27,.19,.71,.93,.12,.09),
    (64,105,40,30,.21,.72,.87,.10,.13),
    (48,83,36,18,.15,.70,.91,.12,.06),
    (56,95,38,23,.17,.72,.86,.08,.11),
    (72,109,40,32,.20,.79,.92,.11,.08),
]


def anatomy(rng,n,h,i):
    y,x = (np.indices((n,n))-(n-1)/2)/n
    def oval(cx,cy,a,b,theta=0.):
        u,v = x-cx,y-cy
        c,s = np.cos(theta),np.sin(theta)
        return ((u*c+v*s)/a)**2+((v*c-u*s)/b)**2 <= 1
    latent = []
    theta = rng.uniform(-.4,.4)
    cx,cy = rng.uniform(-.025,.025,2)
    for k in range(2):
        body = oval(cx,cy,.404,.359,theta)
        z = body * .94
        z[oval(cx,cy,.38,.337,theta)] = 1.024
        z[oval(-.14,0,.144,.21,theta)] = .34 if i%3==0 else .92
        z[oval(.15,-.03,.123,.187,-theta)] = .39 if i%3==0 else 1.08
        z[oval(.01,.234,.078,.057)] = 1.69
        z[oval(.01,.234,.048,.035)] = 1.12
        z[oval(-.063,.12,.032,.037)] = 1.09
        z[oval(.165+.009*k,-.075,.049,.041+.006*k)] = .835
        z[oval(-.21,.06,.027,.026)] = 1.29+.016*k
        latent.append(z)
    z = np.stack(latent)
    z += rng.normal(0,.00065,z.shape)*(z>0)
    change = np.zeros_like(z)
    change[i%2,oval(.166,-.076,.033,.034)] = -.064 if i%2 else .095
    change[:,oval(-.063,.12,.032,.037)] = .145
    change[1,oval(-.21,.06,.024,.021)] = -.031
    kernel = [h,1-2*h,h]
    return convolve1d(convolve1d(np.stack([z,z+change]),kernel,-1),kernel,-2)*(np.hypot(x,y)<=.48)


def linear(q,d,f,transpose=False):
    def mix(a):
        left = np.pad(a,((0,0),(0,0),(1,0)))[:,:,:-1]
        right = np.pad(a,((0,0),(0,0),(0,1)))[:,:,1:]
        return .56*a+.22*(left+right)+(.5*d[...,None])*(right-left)
    if transpose:
        d = -d
        return np.stack([(m.T@a.ravel()).reshape(q['mask'].shape)
                         for m,a in zip(q['rays'],mix(f))])
    p = np.stack([m@a.ravel() for m,a in zip(q['rays'],f)]).reshape(q['y'].shape)
    return mix(p)


def replay(q,x,d,b,memory):
    l = linear(q,d,x)
    I,a = q['fluence'][...,None],q['soft'][...,None]
    w,r = q['fraction'],q['retention'][:,None]
    lo,hi = a*np.exp(-.036*l),(1-a)*np.exp(-.018*l)
    p = I*(lo+hi)
    F = np.empty_like(p)
    for v in range(p.shape[1]):
        for k in range(2):
            F[k,v] = (1-w.sum())*p[k,v]+w@memory
            memory = r*memory+(1-r)*p[k,v]
    H = -np.log(F/I)/.026+b/I
    P = np.stack([m@z.ravel() for m,z in zip(q['rays'],x)]).reshape(l.shape)
    derivative = (1-w.sum())*I*(.036*lo+.018*hi)*np.gradient(
        np.pad(P,((0,0),(0,0),(1,1))),axis=-1)[:,:,1:-1]/(.026*F)
    return H,memory,derivative


def exam(i):
    rng = np.random.default_rng(739661+571*i)
    n,B,V,U,h,pitch,r,w0,w1 = CONFIG[i]
    X = anatomy(rng,n,h,i)
    C = rng.uniform(-.71,.71,B)
    C[[3,-6]] = [-1.5,1.5]
    memory = np.ones((2,B))
    for epoch,v in enumerate((V,U)):
        shape = (2,v)
        jitter = .39 if i>=9 else .14
        angle = (np.arange(v)+rng.uniform(-jitter,jitter,shape))*2*np.pi/v+rng.uniform(-2,5,(2,1))
        D = np.clip(.19*np.sin(3*angle)+rng.normal(0,.13,shape),-.4,.4)
        D[0,0],D[1,-1] = -.4,.4
        encoder = np.clip(D+rng.normal(0,.095,shape),-.4,.4)
        q = setup(dict(n=n,angle=angle,radius=n*rng.uniform(1.55,3.9),pitch=pitch,
                  spread=h,y=np.zeros((*shape,B)),encoder=encoder,epoch=epoch,
                  fluence=rng.uniform(.65,1.35,shape),soft=rng.uniform(.1,.9,shape),
                  retention=np.array([0. if i==3 else .22,r]),fraction=np.array([w0,w1])))
        if i<3:
            q['soft'][:,::2]=.1
            q['soft'][:,1::2]=.9
        H,memory,der = replay(q,X[epoch],D,C,memory)
        lock = np.zeros(shape,bool)
        if i>=3:
            lock[0,v//3] = lock[1,-1] = True
        encoder[lock] = D[lock]
        for _ in range(500):
            valid = np.ones(H.shape,bool)
            spike = np.zeros(H.shape,bool)
            for k,j in np.ndindex(shape):
                cols = rng.permutation(B)
                count = int(.15*B) if 6<=i<9 else int(.075*B)
                valid[k,j,cols[:count-2]] = False
                spike[k,j,cols[count-2:count]] = True
            valid[lock] = False
            ordinary = valid & ~spike
            if ordinary.mean(1).min() >= .65:
                break
        def noise(z):
            return .0038+.0016*np.clip(z/n,0,1)
        cond = np.linalg.norm(ordinary*der/noise(H),axis=2)
        assert cond[~lock].min()>=700 and ordinary.mean(1).min()>=.65
        assert ordinary.mean(2)[~lock].min()>=.85
        y = H+rng.normal(size=H.shape)*noise(H)
        y += spike*rng.choice([-1.,1.],H.shape)*rng.uniform(.25,1.8,H.shape)
        y[~valid]=0
        q.update(valid=valid,y=y,sigma=noise(y))
        yield q,X[epoch],D,C,H

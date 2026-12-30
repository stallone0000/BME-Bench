import numpy as np

names = 'Pooled Bridge Blink Motion Burst Blackout Combined Skew Bank Rebound Pickup Drift Dense'.split()
axes = 'Field Erased Gain Weights'.split()
pooled = [.040, .0578, .00845, .000017]
ordinary = [.044, .062, .00935, .0000198]
high_pickup = [.044, .062, .0107, .0000198]
combined = [.058, .086, .0107, .0000245]
limits = [pooled, ordinary, high_pickup, high_pickup, ordinary, ordinary,
          combined, ordinary, ordinary, ordinary, high_pickup, ordinary, ordinary]
n = np.arange(1024)
t = n/256
c = np.arange(20)[:,None]
B = np.clip(1-abs(2*t-np.arange(9)[:,None]),0,1)
sites = np.delete(np.indices((3,7)).reshape(2,-1).T,3,0)
dist = ((sites[:,None]-sites)**2).sum(2)
i,j = np.where(np.triu(dist==1))
edges = np.eye(20)[i]-np.eye(20)[j]

def session(f,s):
    rng = np.random.default_rng([8317259,f,s])
    normal, uniform = rng.standard_normal, rng.uniform
    modes = np.linalg.qr(np.exp(-dist/1.7)@normal((20,8)) + .38*normal((20,8)))[0]
    for w in range(6):
        reset = w in (0,2+(f+s)%3)
        if reset:
            h = uniform(.38 if f in (1,6,12) else .14,.62,len(i))
            h[:2] = [0,.62]
            bridge = np.linalg.inv(np.eye(20)+(edges.T*h)@edges)
            delay = uniform(.31 if f==7 else .03,.42,(20,1))
            delay[:2,0] = [.03,.42]
            b = rng.permutation(np.linspace(.82,1.23,20))[:,None] if f==11 else uniform(.91,1.15,(20,1))
            g = b.copy()
            tail = np.zeros_like(g)
        active = (n%512<128)&reset
        pilot = 2.8*active*np.sin(128*np.pi*t)
        drive = pilot+9*active*np.sin(2*np.pi*(76+2*c)*t)
        k = np.arange(16,161)
        spectrum = (normal((8,145))+1j*normal((8,145)))*(
            (35/k)**.58+2*np.exp(-((k-42)/5)**2)+1.3*np.exp(-((k-86)/10)**2))
        side = (sites[:,1]<3) == bool((s+w)%2)
        spectrum[:,20:32] *= (1-.65*(modes[side]**2).sum(0))[:,None]
        spectrum[:,62:85] *= 1+(.48 if f==9 else .18)*(w%3)
        X = modes@np.fft.irfft(np.pad(spectrum,((0,0),(16,352))),n=1024)
        X *= uniform(3.85,4.15)/X.std()
        U = bridge@(X+drive)
        eye = normal(1024)*.8 + .22*X[0]
        muscle = normal(1024)*1.6 + .15*X[12]
        for center in uniform(.1,3.9,4):
            eye += (49 if f in (2,6,10) else 24)*np.exp(-((t-center)/.087)**2)
            muscle += (21 if f in (3,6,10) else 10)*normal(1024)*np.exp(-((t-center)/.18)**2)
        aux = np.stack((eye,muscle))
        V = (1-delay)*U + delay*np.column_stack((tail,U[:,:-1]))
        tail = U[:, -1:]
        for witness in aux:
            V += ((.26 if f==10 else .16)*normal((20,1))+.14*normal((20,9)))@B*witness
        knots = [g]
        for block in np.split(V,8,axis=1):
            q = np.mean(block**2,axis=1,keepdims=True)
            g = .42*g+.58*b*(.60+.69/(1+q/36))
            knots.append(g)
        G = np.hstack(knots)@B
        # Two contact noise classes with changing impedance.
        sigma = X.std()*rng.permutation(np.r_[uniform(.015,.020,12),uniform(.12,.16,8)])[:,None]
        y = G*V+sigma*normal(V.shape)
        valid = (abs(y)<uniform(32,38)) & (rng.random(y.shape)>.055)
        for a in np.arange(0,1024,128)+rng.integers(0,30,8):
            count = 4 if f in (6,8) else 3
            valid[rng.choice(20,count,replace=False),a:a+90] = False
        length = 8 if f in (5,6) else 6
        for a in np.arange(0,1024,128)+rng.integers(10,110,8):
            valid[:,a:a+length] = False
        if w==5:
            valid[:,-1] = False
        for _ in range(75 if f in (4,6,12) else 40):
            a = rng.integers(1000)
            y[rng.integers(20),a:a+21] += rng.choice([-1,1])*uniform(3,24)*np.exp(-np.arange(21)/9)
        y.flat[rng.choice(y.size,250,replace=False)] += normal(250)*18
        y[~valid] = 0
        yield dict(y=y,valid=valid,modes=modes,pilot=pilot,aux=aux,basis=B,sigma=sigma),X,G

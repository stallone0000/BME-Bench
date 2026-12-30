import numpy as np

names = 'bridge settling blackout delay banks rebound dispersion dense eye muscle coupled combined'.split()
n = np.arange(1024)
t = n/256
B = np.maximum(0., 1-abs(2*t-np.arange(9)[:,None]))
sites = [(i,j) for i in range(3) for j in range(7) if (i,j)!=(0,3)]
E = np.array([np.eye(20)[a]-np.eye(20)[b] for a,(i,j) in enumerate(sites)
              for b,(k,l) in enumerate(sites[:a]) if abs(i-k)+abs(j-l)==1])
C = np.arange(20)[:,None]

def rms(x):
    return np.mean(x*x)**.5

def session(i):
    r = np.random.default_rng(718310+i)
    modes = np.linalg.qr(np.column_stack([np.ones(20), [j-3 for _,j in sites],
                                         r.normal(size=(20,6))]))[0]
    wide = i in (4,11)
    for w in range(6):
        reset = w in (0,2+i%3)
        if reset:
            for _ in range(1000):
                h = r.uniform(.39 if i in (0,7,11) else .06,.62,len(E))
                inv = np.linalg.inv(np.eye(20)+(E.T*h)@E)
                L = inv@modes
                if 1.5 <= np.linalg.cond(L) <= 3.5:
                    break
            else:
                raise ValueError("bridge")
            delay = r.uniform(.34 if i==3 else .03,.42,(20,1))
            base = r.uniform(.82,1.23,20)
            if i==6:
                base = np.where(base<1,.82,1.23)
            g0, tail = base, np.zeros((20,1))
        f = np.arange(16,161)
        amp = (16/f)**.8 + 6*np.exp(-((f-41)/5)**2) + 3*np.exp(-((f-86)/9)**2)
        spec = np.zeros((8,513),complex)
        spec[:,f] = amp*(r.normal(size=(8,len(f)))+1j*r.normal(size=(8,len(f))))
        side = (-1)**i
        spec[1,33:50] += side*spec[0,33:50]*(.85 if w<3 else -.45)
        spec[:2,74:99] *= (.4 if w<3 else (3 if i==5 else 1.6))
        X = modes@np.fft.irfft(spec)
        X *= r.uniform(3.86,4.14)/rms(X)
        gate = reset & (n%512<128)
        pilot = gate*2.8*np.sin(128*np.pi*t)
        U = inv@(X+pilot+9*gate*np.sin(2*np.pi*(76+2*C)*t))
        blink = sum(np.exp(-((t-u)/.066)**2) for u in r.uniform(.2,3.8,4))
        aux = np.array([(blink+.07*r.normal(size=1024))*(24 if i in (8,10,11) else 10),
                        (r.normal(size=1024)+.09*X[4])*(7 if i>=9 else 3)])
        pickup = r.normal(size=(20,2,9))*(.22 if i>=8 else .14)
        V = (1-delay)*U+delay*np.hstack((tail,U[:,:-1]))+((pickup@B)*aux).sum(1)
        tail = U[:, -1:]
        g = [g0]
        for q in np.mean(V.reshape(20,8,128)**2,2).T:
            g.append(.42*g[-1]+.58*base*(.60+.69/(1+q/36)))
        g0 = g[-1]
        G = np.array(g).T@B
        lo = min([r.choice(20,12,replace=False) for _ in range(60)],key=lambda s: np.linalg.cond(L[s]))
        hi = np.setdiff1d(np.arange(20),lo)
        sigma = r.uniform(.12,.135,(20,1))
        sigma[lo] = r.uniform(.015,.0165,(12,1))
        sigma *= rms(X)
        y = G*V+r.normal(size=X.shape)*sigma
        for _ in range(2000):
            valid = (abs(y)<18)&(r.random(X.shape)>=.062)
            for k in range(8):
                p = 128*k+r.integers(5,115)
                valid[:,p:p+(8 if i in (2,11) else r.integers(6,9))] = False
            for k in range(3):
                p = 340*k+r.integers(245)
                for group in (lo,hi):
                    valid[r.choice(group,3+wide,replace=False),p:p+90] = False
            if .18<=1-valid.mean()<=.26 and max(map(len,''.join(map(str,(~valid.any(0)).astype(int))).split('0')))<=8:
                break
        else:
            raise ValueError('loss')
        heavy = i in (1,7,11)
        for size,count in [(1,170 if heavy else 75),(18,39 if heavy else 14)]:
            for _ in range(count):
                p = r.integers(1025-size)
                y[r.integers(20),p:p+size] += r.choice([-1,1])*(14 if size==1 else 8*np.exp(-np.arange(18)/10))
        y[~valid] = 0
        yield dict(y=y,valid=valid,modes=modes,pilot=pilot,aux=aux,basis=B,sigma=sigma),X,G

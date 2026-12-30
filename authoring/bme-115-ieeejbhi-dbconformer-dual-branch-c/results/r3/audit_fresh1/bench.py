import numpy as np

names = "bridges transients outages delay banks rebound dispersion dense eye muscle dual combined".split()
grid = np.delete(np.indices((3,7)).reshape(2,-1).T,3,0)
i,k = np.where(np.triu(abs(grid[:,None]-grid).sum(2)==1))
D = np.eye(20)[i]-np.eye(20)[k]
smooth = np.linalg.eigh(D.T@D)[1][:,:8]
n = np.arange(1024)
t = n/256
B = np.maximum(1-abs(np.arange(9)[:,None]-2*t),0)
J = n%512<128
pilot = J*2.8*np.sin(128*np.pi*t)
drive = pilot+J*9*np.sin(2*np.pi*(76+2*np.arange(20)[:,None])*t)

def rms(x):
    return np.sqrt(np.mean(x*x))

def field(r,m,j,s):
    f = np.arange(16,161)
    c = (r.normal(size=(8,145))+1j*r.normal(size=(8,145)))/np.sqrt(f)
    x = m@np.fft.irfft(np.pad(c,((0,0),(16,352))))
    x /= rms(x)
    for side in [-1,1]:
        v = np.exp(-((grid[:,1]-3-side*1.7)**2+(grid[:,0]-1)**2)/2)
        v = m@(m.T@v)
        rhythm = np.sin(2*np.pi*r.integers(36,48)*t/4+r.uniform(0,6))
        rhythm += .65*np.cos(2*np.pi*r.integers(74,100)*t/4+r.uniform(0,6))
        strength = (.28 if j in (1,2) else (2.6 if s==5 else 1.6) if j==4 else 1) if side==(-1)**s else 1
        x += strength*v[:,None]*rhythm
    return x*(r.uniform(3.87,4.13)/rms(x))

def session(s):
    r = np.random.default_rng(15816713+s*173)
    m = np.linalg.qr(smooth+.035*r.normal(size=(20,8)))[0]
    for j in range(6):
        reset = j in (0,2+s%3)
        if reset:
            for _ in range(1000):
                h = r.uniform(.32 if s in (7,11) else .08,.62,len(D))
                if s==0:
                    h[::4] = .62
                    h[1::5] = 0
                L = np.eye(20)+D.T@(h[:,None]*D)
                if 1.5<=np.linalg.cond(np.linalg.solve(L,m))<=3.5:
                    break
            else:
                raise ValueError('bridge')
            delta = r.uniform(.03,.42,(20,1))
            base = r.uniform(.82,1.23,20)
            if s==3:
                delta[::2],delta[1::2] = .03,.42
            if s==6:
                base[::2],base[1::2] = .82,1.23
            prior = np.zeros((20,1))
            end = base
        X = field(r,m,j,s)
        U = np.linalg.solve(L,X+drive*reset)
        eye = sum(np.exp(-((t-a)/.12)**2) for a in r.uniform(.2,3.8,3))
        muscle = r.normal(size=1024)*(.35+np.sin(3*t)**6)
        aux = np.array([(30 if s in (8,10,11) else 12)*eye+.1*X[2],
                        (11 if s in (9,10,11) else 4)*muscle])
        pickup = r.normal(size=(20,2,9))*(.29 if s>=8 else .17)
        V = U+delta*(np.column_stack([prior,U[:,:-1]])-U)+((pickup@B)*aux).sum(1)
        prior = U[:, -1:]
        knots = [end]
        for block in np.split(V,8,axis=1):
            end = .42*end+.58*base*(.60+.69/(1+np.mean(block**2,axis=1)/36))
            knots.append(end)
        G = np.stack(knots,1)@B
        for _ in range(500):
            bad = r.choice(20,8,replace=False)
            if np.linalg.svd(np.delete(np.linalg.solve(L,m),bad,0),compute_uv=False)[-1]>.19:
                break
        sigma = r.uniform(.015,.017,(20,1))
        sigma[bad] = r.uniform(.12,.15,(8,1))
        sigma *= rms(X)
        y = G*V+r.normal(size=X.shape)*sigma
        valid = abs(y)<18
        length = 8 if s in (2,11) else 6
        for start in np.arange(8)*128+r.integers(15,105,8):
            valid[:,start:start+length] = False
        for start in [74,370,757]:
            bank = r.choice(20,8 if s in (4,11) else 6,replace=False)
            valid[bank,start:start+90] = False
        count = int(y.size*(.24 if s==11 else .194))-np.sum(~valid)
        if count>0:
            valid.flat[r.choice(np.flatnonzero(valid),count,replace=False)] = False
        assert .18<=1-valid.mean()<=.26
        assert max(np.diff(np.r_[-1,np.where(valid.any(0))[0],1024]))==length+1
        many = s in (1,7,11)
        y.flat[r.choice(y.size,96 if many else 28,replace=False)] += r.normal(0,12,96 if many else 28)
        for _ in range(5 if many else 2):
            a = r.integers(0,1000)
            y[r.integers(20),a:a+20] += r.choice([-15,15])*np.exp(-np.arange(20)/12)
        yield dict(y=y*valid,valid=valid,modes=m,pilot=pilot*reset,aux=aux,basis=B,sigma=sigma),X,G

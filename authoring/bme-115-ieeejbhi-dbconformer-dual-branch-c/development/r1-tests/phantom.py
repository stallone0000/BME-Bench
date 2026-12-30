import numpy as np

names = ['Pooled','Bridge','Blink','Motion','Burst','Blackout','Combined']
axes = 'Field Erased Gain Temporal Weights Margin'.split()
limits = np.array([
 [.0485,.063,.0104,.051,.000020,.117],
 [.048,.060,.011,.063,.0000225,.155],
 [.047,.058,.0125,.045,.000024,.094],
 [.053,.071,.0113,.068,.000022,.174],
 [.046,.058,.0112,.047,.0000185,.088],
 [.0465,.060,.0082,.050,.0000195,.098],
 [.064,.085,.013,.075,.000022,.202]])
n = np.arange(1024)
t = n/256
c = np.arange(20)[:,None]
B = np.clip(1-abs(2*t-np.arange(9)[:,None]),0,1)
sites = np.delete(np.indices((3,7)).reshape(2,-1).T,3,0)
dist = ((sites[:,None]-sites)**2).sum(2)
i,j = np.where(np.triu(dist==1))
edges = np.eye(20)[i]-np.eye(20)[j]

def session(f,s):
    rng = np.random.default_rng([97021,f,s])
    normal, uniform = rng.standard_normal, rng.uniform
    modes = np.linalg.qr(np.exp(-dist/2.4)@normal((20,8)))[0]
    for w in range(6):
        reset = w in (0,2+(f+s)%3)
        if reset:
            h = uniform(.29 if f in (1,6) else .02,.62,len(i))
            h[:2] = [0,.62]
            bridge = np.linalg.inv(np.eye(20)+(edges.T*h)@edges)
            delay = uniform(.03,.42,(20,1))
            delay[:2,0] = [.03,.42]
            b = uniform(.84,1.21,(20,1))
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
        spectrum[:,62:85] *= 1+.18*(w%3)
        X = modes@np.fft.irfft(np.pad(spectrum,((0,0),(16,352))),n=1024)
        X *= uniform(3.3,4.7)/X.std()
        U = bridge@(X+drive)
        eye = normal(1024)*.8 + .22*X[0]
        muscle = normal(1024)*1.6 + .15*X[12]
        for center in uniform(.1,3.9,4):
            eye += (36 if f in (2,6) else 14)*np.exp(-((t-center)/.087)**2)
            muscle += (17 if f in (3,6) else 6)*normal(1024)*np.exp(-((t-center)/.18)**2)
        aux = np.stack((eye,muscle))
        V = (1-delay)*U + delay*np.column_stack((tail,U[:,:-1]))
        tail = U[:, -1:]
        for witness in aux:
            V += (.16*normal((20,1))+.09*normal((20,9)))@B*witness
        knots = [g]
        for block in np.split(V,8,axis=1):
            q = np.mean(block**2,axis=1,keepdims=True)
            g = .42*g+.58*b*(.60+.69/(1+q/36))
            knots.append(g)
        G = np.hstack(knots)@B
        sigma = uniform(.032,.071,(20,1))*(1.17 if f==6 else 1)
        y = G*V+sigma*normal(V.shape)
        valid = (abs(y)<uniform(17,24)) & (rng.random(y.shape)>.045)
        for _ in range(7):
            a = rng.integers(930)
            valid[rng.choice(20,3,replace=False),a:a+90] = False
        for a in rng.integers(1020,size=9 if f in (5,6) else 2):
            valid[:,a:a+(3 if f in (5,6) else 1)] = False
        if w==5:
            valid[:,-1] = False
        for _ in range(19 if f in (4,6) else 5):
            a = rng.integers(1010)
            y[rng.integers(20),a:a+13] += rng.choice([-1,1])*uniform(4,18)*np.exp(-np.arange(13)/8)
        y.flat[rng.choice(y.size,65,replace=False)] += normal(65)*13
        y[~valid] = 0
        yield dict(y=y,valid=valid,modes=modes,pilot=pilot,aux=aux,basis=B,sigma=sigma),X,G

import numpy as np
from scipy.ndimage import gaussian_laplace

protocols = ['staggered','periodic','late','bursts']
regimes = ['thin septa','opposed null','fast decay','wrapped field','fat islands','reversing drift']
axes = ['detail','unseen','decay','calibration','inlier']
limits = np.array([[0.00840, 0.00868, 0.00456, 0.00295, 0.01105],
                   [0.00995, 0.00940, 0.00490, 0.00310, 0.01110],
                   [0.00971, 0.00945, 0.00545, 0.00350, 0.01345],
                   [0.00905, 0.01260, 0.00555, 0.00324, 0.01140],
                   [0.01165, 0.01270, 0.00645, 0.00418, 0.01600]])

def encode(z,s):
    return np.fft.fftshift(np.fft.fft2(z[...,None]*s.astype(complex),axes=(1,2),norm='ortho'),axes=(1,2))

def make(i):
    a,b = divmod(i,6)
    rng = np.random.default_rng(392911+i)
    h,w = [(34,38),(40,36),(36,42),(38,34),(42,40),(32,36)][b]
    c,n = [6,7,6,8,7,6][b], [4,5,6,4,5,7][b]
    r,d = np.indices((h,w))
    v,u = (r-h//2)/h,(d-w//2)/w
    B = np.stack((np.ones_like(v),-2*np.pi*v,-2*np.pi*u),-1)
    th = rng.uniform(-.65,.65)
    x,y = 2*(u*np.cos(th)+v*np.sin(th)),2*(v*np.cos(th)-u*np.sin(th))
    def oval(dx,dy,rx,ry):
        return np.clip(.5+(1-np.hypot((x-dx)/rx,(y-dy)/ry))*min(rx*w,ry*h)*.55,0,1)
    mask = oval(0,0,.82,.91)
    rim = mask-oval(0,0,.73,.82)
    tissue = .57+.08*np.cos(5*x+th)*np.sin(4*y)
    fat = .11+.7*rim+.06*np.cos(6*y)
    rate = 31+12*np.sin(5*x+th)
    for j in range(10):
        island = oval(*rng.uniform(-.54,.54,2),*rng.uniform(.065,.235,2))
        tissue += island*(rng.uniform(.13,.91)-tissue)
        rate += island*(rng.uniform(0,120)-rate)
        fat += island*((.96 if b==4 else rng.random())-fat)
    tube = np.clip(1.25-abs(x-.23*np.sin(6*y+th))*w*.54,0,1)
    tissue += tube*((.04 if b==0 else .93)-tissue)
    if b==1: fat += oval(.1,0,.43,.56)*(.5-fat)
    if b==2: rate += oval(-.1,.1,.45,.48)*(120-rate)
    amp = mask*tissue
    field = (145 if b==3 else 63)*np.sin(1.45*x+.68*y+th)
    t = np.array([0,.75,1.5,2])/220
    T = t[:,None,None]
    X = amp*(1-fat+fat*np.exp(-440j*np.pi*T))*np.exp(1j*(3*x-2*y+th)+(2j*np.pi*field-rate)*T)
    theta = 2*np.pi*np.arange(c)/c+th
    q = x[...,None]*np.cos(theta)+y[...,None]*np.sin(theta)
    s = np.exp(1.55*q+1j*(theta+1.6*(x[...,None]*np.sin(theta)-y[...,None]*np.cos(theta))))
    s = (s/np.linalg.norm(s,axis=-1,keepdims=True)).astype('c8')
    K = encode(X,s)
    ends = rng.uniform(-1,1,(2,n,3))*[1.5,2,2]
    ends[:,0]=0
    if b==5: ends[:,1]=[[1.5,-2,2],[-1.5,2,-2]]
    P = ends[0]*(1-T/t[-1])+ends[1]*(T/t[-1])
    M = np.exp(1j*np.einsum('hwk,esk->eshw',B,P))
    noise = [.00088,.00099,.00083,.00117][a]*rng.uniform(.76,1.2,(4,c))
    nn = rng.uniform(.00032,.00053,4)
    def noisy(k,std):
        return k+std*(rng.standard_normal(k.shape)+1j*rng.standard_normal(k.shape))
    sl = np.s_[h//2-2:h//2+3,w//2-2:w//2+3]
    nav = noisy(M[(slice(None),slice(None))+sl][...,None]*K[(slice(None),)+sl][:,None],nn[:,None,None,None,None])
    shot = np.full((4,h,w),-1,'i2')
    Y = np.zeros_like(K)
    bad = np.zeros(K.shape,bool)
    for e in range(4):
        labels = rng.integers(1,n,(h,w))
        if a==0:
            keep = (r+2*d+e)%4!=0
            labels = 1+(r+d+e)%(n-1)
        elif a==1:
            keep = (r+e)%4!=0
            labels = 1+(r+e)%(n-1)
        elif a==2:
            keep = rng.random((h,w)) < .97-.065*e-.48*np.hypot(u,v)
        else:
            keep = rng.random((h,w)) < .79
        shot[e,keep]=labels[keep]
        shot[e,h//2-4:h//2+5,w//2-4:w//2+5]=0
        active = shot[e]>=0
        z = noisy(K[e]*M[e,shot[e],r,d,None],noise[e])
        hit = rng.random(z.shape)<(.003 if a==3 else .006)
        if a==3:
            hit |= np.roll(hit,1,axis=1)|np.roll(hit,2,axis=1)
        hit &= (shot[e]>0)[...,None]
        bad[e]=hit
        z[hit] += rng.uniform(.035,.19,hit.sum())*np.exp(2j*np.pi*rng.random(hit.sum()))
        Y[e,active]=z[active]
    train = dict(times=t,sens=s,shot=shot,y=Y.astype('c8'),nav=nav.astype('c8'),noise=noise,nav_noise=nn)
    return train,(X,K,P,B,bad)

def metrics(train,truth,Z,p):
    X,K,P,B,bad = truth
    Z = Z.astype(complex)
    L = encode(Z,train['sens'])
    shot = train['shot']
    U = shot<0
    I = (~U[...,None]) & ~bad
    phase = np.einsum('ehwk,hwk->ehw',p[np.arange(4)[:,None,None],shot],B)
    pred = L*np.exp(1j*phase[...,None])
    def detail(x):
        return np.stack([gaussian_laplace(abs(z),.85,mode='reflect',truncate=4.) for z in x])
    def loss(x):
        return np.log(np.maximum(abs(x[0]),1e-6)/np.maximum(abs(x[3]),1e-6))
    norm = np.linalg.norm
    def rms(x): return np.sqrt(np.mean(abs(x)**2))
    J = rms(np.einsum('hwk,esk->eshw',B,(p-P)[:,1:]))
    return np.array([norm(detail(Z)-detail(X))/norm(detail(X)),norm((L-K)[U])/norm(K[U]),
                     rms((loss(Z)-loss(X))[abs(X[0])>=.2]),np.hypot(norm(Z-X)/norm(X),J/np.sqrt(2)),
                     norm((pred-train['y'])[I])/norm(K[I])])

import numpy as np
from scipy.ndimage import gaussian_filter1d as blur

# fold geometry, temporal spread, drift rate, sensor floor, contact faults,
# ocular level, dropout, articulation interval scale, pause probability
PROFILES = [
    (.24, .95, 90, .145, .020, 1.4, .04, 1., .22),
    (.58, .85, 70, .135, .024, 1., .07, 1., .17),
    (.28, 1.23, 85, .13, .023, 1., .05, .85, .12),
    (.29, .93, 37, .13, .030, 1., .05, 1., .20),
    (.32, .96, 96, .18, .012, 1., .03, 1., .18),
    (.23, .90, 77, .13, .065, 1., .04, .96, .13),
    (.34, .98, 90, .14, .023, 4., .04, 1., .19),
    (.26, .92, 67, .13, .024, 1., .19, 1., .15),
    (.34, 1.08, 62, .14, .021, 1., .06, .76, .10),
    (.21, .92, 59, .14, .022, 1., .04, 1., .43),
    (.52, 1.07, 55, .14, .037, 2., .08, .91, .13),
    (.43, 1.14, 48, .155, .043, 2.3, .12, .88, .23),
]


def record(seed, profile, n=3072):
    mix, width, period, floor, fault, eog, loss, rate, pause = PROFILES[profile]
    rng = np.random.default_rng([seed, profile])
    rand = rng.normal
    u = rng.uniform
    t = np.arange(n)
    # Smoothly overlapping syllabic responses in four tonotopic regions.
    vowels = np.array([[1,.72,.26,.13],[.85,.25,.72,.36],[.92,.48,.18,.45],
                       [.42,.79,.92,.19],[.45,.32,.68,.94],[.68,.94,.33,.56]])
    x = np.zeros((4,n))
    i = 5.
    while i < n-6:
        length = u(1.2,2.35)*rate**.5
        j = np.arange(max(0,int(i)-10),min(n,int(i)+13))
        a = vowels[rng.integers(len(vowels))]*u(.53,1.08)*np.exp(rand(size=4)*.07)
        r = (j-i)/length
        x[:,j] += a[:,None]*np.exp(-.5*(r/np.where(r<0,.84,1.20))**2)
        i += rate*u(6.4,11.5) + (rng.random()<pause)*u(5,17)
    x = x.clip(0,1.3)
    # Lead fields sampled on a staggered cap, signed dipolar spatial modes.
    m = 28
    angle = np.pi*(3-np.sqrt(5))*np.arange(m)
    z = np.linspace(.98,-.24,m)
    cap = np.c_[np.cos(angle)*np.sqrt(1-z*z),np.sin(angle)*np.sqrt(1-z*z),z]
    smooth = np.exp((cap@cap.T-1)*3.5)
    q,_ = np.linalg.qr(smooth@rand(size=(m,11)))
    q *= np.sqrt(m)
    G,H,B = q[:,:4],q[:,4:8],q[:,8:]
    G = G + mix*np.roll(G,1,axis=1) + .22*H + .38*B[:,[1,0,1,2]]
    H = .49*H + .23*np.roll(G,1,axis=1)
    d = .84*np.sin(2*np.pi*t/(period*4)+1.6*np.sin(t/period)+u(0,6))
    d += .12*np.sin(t/15+u(0,6))
    lags = np.arange(13)
    h = []
    for b in range(4):
        p = np.exp(-.5*((lags-u(3.6,4.6))/(width*u(.9,1.12)))**2)
        v = np.exp(-.5*((lags-9)/1.55)**2)
        h.append(p/p.sum()-.28*v/v.sum())
    h = np.array(h)
    w = np.array([np.convolve(xx,hh)[:n] for xx,hh in zip(x,h)])
    w = (1-abs(d))*w + np.maximum(d,0)*np.roll(w,1,1) + np.maximum(-d,0)*np.roll(w,-1,1)
    w[:,[0,-1]]=0.
    nuisance = blur(rand(size=(3,n)),2.,axis=1)*eog
    for j in rng.integers(0,n,n//52):
        nuisance[0] += eog*u(.7,3)*np.exp(-.5*((t-j)/2.5)**2)
    sigma = floor*u(.69,1.35,(m,1))
    y = G@w + H@(w*d) + B@nuisance
    y += sigma*(rand(size=y.shape)+.44*blur(rand(size=y.shape),1,axis=1))
    for b in range(m):
        for j in rng.integers(0,n,int(fault*n/6)):
            k = min(n-j,rng.integers(2,13))
            y[b,j:j+k] += u(.6,3.)*(rand()+rand(size=k))
    valid = rng.random((m,n//16)).repeat(16,axis=1)>loss
    valid[:12,valid.sum(0)<14]=True
    y[~valid]=0.
    info = dict(eeg=y, valid=valid, G=G, H=H, B=B, sigma=sigma[:,0], h=h, vowels=vowels,
                noise=rand(size=(n//8,32)))
    return info,x**1.6,d

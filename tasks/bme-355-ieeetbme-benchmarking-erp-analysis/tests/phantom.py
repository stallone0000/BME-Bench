"""Synthetic stimulus pairs and matched no-stimulus backgrounds."""
import numpy as np
from scipy.fft import rfft, irfft, rfftfreq

# SOA, background, alpha peak, slow power, ocular burden, jitter,
# late gain, muscle load, discriminative contrast, latency drift
SETTINGS = [
    (28,1.00,10,1.0,1.0,1.0,1.00,1.0,1.00,0),
    (18,1.05,11,1.0,1.1,1.2,1.00,1.0,1.00,6),
    (37,1.10, 8,1.2,1.0,1.0, .90,1.3,1.00,12),
    (50, .95,12,1.1,2.8,1.1,1.00,1.0, .90,0),
    (24,1.00, 9,1.6, .9,1.2,1.15, .8, .95,12),
    (42,1.10,10, .9,1.0,1.4,1.10,1.6,1.10,18),
    (32, .95, 8,1.0,1.8,1.3, .85,1.3,1.00,8),
    (22,1.10,12, .8,1.4,1.2,1.05,2.4,1.10,0),
    (56,1.00, 9,1.2,1.1,1.0, .85,1.0, .85,10),
    (26,1.10,11,1.2,1.5,1.0,1.15,1.4, .85,15),
    (34, .95,10,1.1,2.0,1.5,1.00,1.2, .95,18),
    (20,1.05, 9,1.1,1.7,1.3, .95,1.6,1.00,10),
]
# Fp1 Fp2 Fz C3 Cz C4 Pz Oz
MAP = np.array([
    [-.3,-.3,.2,.45,.85,.45,.6,-.4],
    [-.4,-.5,.1,-.3,.3,-.2,.7,1.2],
    [.2,.3,1.0,.1,.65,.1,-.4,-.6],
    [-.7,-.7,-.15,.05,.65,.05,1.1,.3],
    [-.2,-.1,.7,.4,1.,.4,-.4,-.7],
])
def car(x):
    return x - x.mean(axis=-1, keepdims=True)

def make(seed, regime, block):
    r = np.random.default_rng([seed, regime, block])
    gap,level,alpha,slow,ocular,jitter,late,muscle,contrast,drift = SETTINGS[regime]
    gap += int(r.integers(-2,3))
    L = 200 + gap
    n, na, nr = 144, 448, 144
    maps = car(MAP + .09*r.normal(size=MAP.shape))
    clock = np.arange(200)*5 - 200
    base_delay = r.uniform(-16,16)
    def trials(y, query):
        k = len(y)
        a = r.normal(size=(k,1))
        lag = (jitter * (1.12 * r.choice([-1.,1.],size=(k,1)) + .22*r.normal(size=(k,1))))
        if query:
            lag += np.linspace(-1,1,k)[:,None]*drift/30
        # correlated timing of the biphasic sensory complex, slower decision wave
        d = .45*base_delay+lag*16
        u = base_delay+lag*39+r.normal(size=(k,1))*10
        t = clock[None,:]
        def pulse(mu, width):
            return np.exp(-.5*((t-mu)/width)**2)
        y = y[:,None]
        gain = np.clip(1+.23*a+.27*r.normal(size=(k,4)),.25,2.1)
        width = np.clip(1+.07*r.normal(size=(k,1)),.8,1.2)
        p = np.stack([
            -5.8*gain[:,0:1]*pulse(100+d,19*width),
            4.3*gain[:,1:2]*pulse(168+d,30*width),
            -(2.8+1.9*contrast*y)*gain[:,2:3]*pulse(242+.8*u,35*width),
            late*(3.4+3.8*contrast*y)*gain[:,3:4]*pulse(347+u+23*y,48*width),
            late*(1-y)*gain[:,3:4]*2.1*pulse(320+u,50*width),
        ],axis=2)
        subj = .16*r.normal(size=maps.shape) if query else 0.
        field = p @ (maps+subj) + p @ (.03*r.normal(size=(k,*maps.shape)))
        field[:,:40] = 0
        if query:
            # Subject gain and paired-stimulus adaptation
            scale = np.tile([r.uniform(1.15,1.45),r.uniform(.63,.9)],k//2)
            scale *= 1+.14*np.sin(np.linspace(0,3*np.pi,k))
            field *= scale[:,None,None]
        return car(field)
    labels = r.binomial(1,.3,na)
    atlas = trials(labels,False)
    truth = r.binomial(1,.3,(n,2))
    clean = trials(truth.ravel(),True).reshape(n,2,200,8)
    m = n+nr
    # Spatially coloured, frequency-dependent background sources.
    f = rfftfreq(L,.005)
    def noise(psd, count):
        psd = psd/(psd.mean()+1e-20)
        z = r.normal(size=(m,len(f),count))+1j*r.normal(size=(m,len(f),count))
        z[:,0] = 0
        return irfft(z*np.sqrt(.5*L*psd)[None,:,None],n=L,axis=1)
    def sources(psd, topo):
        return noise(psd,len(topo)) @ topo
    roll = 1/(1+(f/39)**10)
    x = noise(roll/(1+(f/5)**1.65),8)*1.75
    x += sources(roll/(1+(f/2.5)**2.2),r.normal(size=(3,8))*.92)*slow
    x += sources(np.exp(-.5*((f-alpha)/1.35)**2),
                 np.stack([maps[1],maps[3],r.normal(size=8)*.4]))*2.65
    x += sources(roll/(1+(f/4)**2),maps[[0,2,3]])*1.75
    time = np.arange(L)
    blink = np.exp(-.5*((time-r.uniform(15,L-15,(m,1)))/r.uniform(8,19,(m,1)))**2)
    blink *= r.binomial(1,.34,(m,1))*r.uniform(8,24,(m,1))
    x += ocular*blink[:,:,None]*np.array([1,.92,.4,.14,.12,.12,.04,0])
    emg = np.exp(-.5*((time-r.uniform(0,L,(m,1)))/11)**2)
    x += muscle*emg[:,:,None]*noise(np.exp(-.5*((f-31)/7)**2),8)*1.4
    x = car(x*level*.40)
    x[:n,:200] += clean[:,0]
    x[:n,gap:] += clean[:,1]
    return (x[:n].copy(), gap, x[n:].copy(), atlas, labels), (clean,truth)

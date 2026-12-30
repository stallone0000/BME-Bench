import numpy as np
from scipy.spatial.transform import Rotation
from scipy.signal import lfilter

# Depth, lateral shift, cranial offset, rates, amplitudes, motion, white floor,
# correlated background, channel losses and transient burden.
PROFILES = [
    (82,  18, 190, 146,  76, 14, 1300, 4, .041, .44, 1,  6),
    (93, -12, 202, 134,  89, 13, 1050, 3, .037, .37, 0,  9),
    (76, -35, 186, 168,  83, 15, 1110, 6, .049, .62, 3, 13),
    (85,  20, 174, 116, 121, 16, 1550, 4, .045, .56, 2,  7),
    (80, -22, 208, 141,  70, 12, 1230, 5, .042, .53, 1, 15),
    (87,  26, 182, 158,  96, 17, 1520, 7, .046, .65, 4,  5),
    (78,   5, 221, 128,  67, 14,  940, 3, .038, .47, 3, 10),
    (90, -20, 194, 152, 103, 18, 1330, 6, .051, .51, 2, 14),
    (73,  33, 203, 143,  82, 13, 1160, 5, .050, .76, 4, 11),
    (85, -26, 179, 162, 111, 12, 1620, 4, .034, .52, 1, 17),
    (81,   9, 214, 138,  73, 15, 1220, 7, .046, .82, 3,  8),
    (91, -14, 188, 123,  94, 16, 1410, 5, .040, .64, 2, 16),
]
K, L, N = 12, 250, 40


def loop(rng, adult, bpm, amplitude, g):
    # Rotate a non-planar vector loop. Beat-level duration and orientation vary.
    q = Rotation.random(random_state=rng).as_matrix()
    pattern = np.array([[.10,.12,-.03], [-.18,.14,.04], [1.,0.,.10],
                        [-.28,-.32,.13], [.21,.16,-.09]])
    if not adult:
        pattern[4] *= rng.uniform(.28,.66)
    pattern += rng.normal(size=(5,3)) * [.022,.027,.023]
    width = np.array([.017,.006,.007,.007,.032]) * rng.uniform(.90,1.14)
    offset = np.array([-.104,-.014,0,.016,.142])
    if adult:
        offset *= [1.55,1.62,1,1.67,1.83]
        width *= 1.53
    series = np.zeros((K*L,3))
    peaks = []
    t = np.arange(K*L)/L
    beat = rng.random()*60/bpm - .5
    phase = rng.random()*6.28
    while beat < K+.5:
        index = int(np.rint(beat*L))
        if 0 <= index < len(t):
            peaks.append(index)
        sl = slice(max(0,index-80), max(0,index+130))
        x = (t[sl,None]-beat)/rng.uniform(.96,1.04)
        pulse = np.exp(-.5*((x-offset)/width)**2)
        spin = Rotation.from_rotvec(rng.normal(0,.032,3)).as_matrix()
        series[sl] += pulse @ (pattern*rng.uniform(.93,1.07,(5,1))) @ spin
        rr = 60/bpm * (1+.068*np.sin(1.57*beat+phase)+rng.normal(0,.023))
        if g in (2,7,11) and 4 < beat < 4.35:
            rr *= .79
        beat += rr
    return (series @ q * amplitude).reshape(K,L,3), np.asarray(peaks)


def maps(s, r):
    d = s[None,:,None,:]-r[:,None,:,:]
    h = np.linalg.norm(d,axis=-1,keepdims=True)
    u = d/h
    a = 1.e5*(3*u[...,None]*u[...,None,:]-np.eye(3))/h[...,None]**3
    return a.transpose(0,1,3,2,4).reshape(len(r),48,6)


def trial(seed,g,j):
    rng = np.random.default_rng([seed,g,j])
    dep,x,z,fr,mr,fa,ma,speed,floor,bg,lost,bursts = PROFILES[g]
    grid = np.arange(-60.,61.,40.)
    s = np.array([[x0,0.,z0] for z0 in grid for x0 in grid])
    s[:,[0,2]] += rng.normal(0,.52,(16,2))
    mask = np.ones((16,3),bool)
    mask[np.arange(16),2*((np.indices((4,4)).sum(0).ravel()+j)%2)] = False
    mask.flat[rng.choice(np.flatnonzero(mask),lost,replace=False)] = False
    obs = mask.ravel()
    C = obs.sum()
    base = np.array([[x,dep,rng.uniform(-22,22)],[rng.uniform(-32,32),rng.uniform(104,132),z]])
    base[:,1] += rng.uniform(-3,3,2)
    t = np.arange(K)[:,None,None]
    phase = rng.uniform(0,2*np.pi,(1,2,3))
    r = base + np.sin(t*rng.uniform(1.,1.85)+phase)*[speed, speed*.6,speed*.75]
    r += lfilter([1],[1,-.66],rng.normal(0,1.2,(K,2,3)),axis=0)
    if g in (4,5,10):
        r[6:,0,0] += np.sign(-x)*9
    fetal,_ = loop(rng,False,fr+rng.uniform(-3,3),fa*rng.uniform(.91,1.09),g)
    mother,peaks = loop(rng,True,mr+rng.uniform(-3,3),ma*rng.uniform(.91,1.09),g)
    m = np.stack((fetal,mother),axis=2)
    a = maps(s,r)
    y = m.reshape(K,L,6) @ a[:,obs].transpose(0,2,1)
    # Uniform magnetic interference, gradient modes and channel floor.
    axes = np.tile(np.eye(3),(16,1))[obs]
    gradients = np.repeat(s[:,[0,2]]/60,3,axis=0)[obs]
    spatial = np.c_[axes, .23*gradients, .13*rng.normal(size=(C,2))]
    sigma = floor*rng.uniform(.79,1.23,C)

    def disturbance(n):
        drive = lfilter([.6],[1,-.8],rng.normal(size=(n,7)),axis=0)
        drive[:,0] += .6*np.sin(2*np.pi*16.7*np.arange(n)/L)
        return bg*drive@spatial.T + rng.normal(size=(n,C))*sigma
    cal = disturbance(2000)
    y += disturbance(K*L).reshape(y.shape)
    for i in range(bursts):
        b = rng.integers(K)
        c = rng.integers(C)
        start = rng.integers(L-36)
        length = rng.integers(7,36)
        y[b,start:start+length,c] += (rng.uniform(.6,2.1)*np.hanning(length)*
                                        rng.normal(size=length))
    return (s,mask,cal,y), (r,m,peaks,a)


def scores(inputs, truth, pos, vec, projected=None):
    r,m,p,a = truth
    s,mask,_,_ = inputs
    unseen = ~mask.ravel()
    norm = np.linalg.norm
    b = maps(s,pos) if projected is None else projected
    f = m[:,:,0] @ a[:,unseen,:3].transpose(0,2,1)
    pred = vec[:,:,0] @ b[:,unseen,:3].transpose(0,2,1)
    delta = pred-f
    at = (p[:,None]+np.arange(-4,5)).ravel()
    at = np.unique(at[(at>=0)&(at<K*L)])
    return np.array([norm(pos-r)/np.sqrt(K*2),
                     norm(vec[:,:,0]-m[:,:,0])/norm(m[:,:,0]),
                     norm(vec[:,:,1]-m[:,:,1])/norm(m[:,:,1]),
                     norm(delta)/norm(f),
                     norm(delta.reshape(K*L,-1)[at])/norm(f)*np.sqrt(K*L/len(at)),
                     norm(np.diff((vec[:,:,0]-m[:,:,0]).reshape(-1,3),axis=0))/
                     norm(np.diff(m[:,:,0].reshape(-1,3),axis=0))])

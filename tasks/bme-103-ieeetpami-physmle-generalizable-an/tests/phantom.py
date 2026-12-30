import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d

N = 1800
C = np.arange(300, 1501, 60)
T = np.arange(N)/30
# cardiac baseline, respiratory baseline, cardiac swing, blue RMS (milli),
# read noise ceiling (milli), shading scale (P), bursts, simultaneous drops, sat dip
REGIMES = {
    'slow_pulse': (61, 13, 6, 2.7, .47, .9, 62, 1, 5),
    'rapid_pulse': (135, 19, 12, 2.8, .52, .9, 75, 1, 8),
    'slow_breath': (88, 10.7, 8, 2.5, .43, 1, 78, 1, 6),
    'rapid_breath': (103, 22, 9, 2.6, .42, 1, 74, 1, 9),
    'low_perfusion': (84, 15, 6, 1.46, .42, 1, 60, 1, 6),
    'read_noise': (96, 17, 7, 2.5, .94, .7, 48, 0, 5),
    'colored_shade': (79, 14, 9, 2.9, .36, 2.35, 67, 1, 8),
    'persistent_motion': (91, 16, 7, 2.9, .42, .9, 176, 1, 7),
    'tracking_loss': (104, 18, 8, 2.8, .4, .8, 70, 4, 7),
    'rate_swing': (101, 16, 24, 2.8, .46, .85, 70, 1, 7),
    'desaturation': (88, 16, 8, 2.9, .38, .9, 65, 1, 15),
    'combined': (112, 20, 15, 2.15, .58, 1.4, 108, 2, 11),
}


def packet(i, j):
    h, r, swing, p, noise, shade, bursts, drops, dip = list(REGIMES.values())[i]
    p *= .001
    rng = np.random.default_rng([417293, i, j])
    u = rng.uniform
    tau = 2*np.pi
    def wave(period):
        return np.sin(tau*T/period + u(0, tau))
    resp = r + u(.82, 1.45)*wave(u(34, 53))
    psi = tau*(u() + resp.cumsum()/N)
    heart = h + swing*wave(u(36, 55)) + u(3.6, 5.4)*np.sin(psi)
    phi = tau*(u() + heart.cumsum()/N)
    envelope = 1 + u(.17, .24)*np.sin(psi+u(-2, 2)) + .075*wave(u(25, 44))
    blue = envelope*(np.cos(phi) + u(.18, .28)*np.cos(2*phi+u(-.6,.6))
                     + u(.065,.12)*np.cos(3*phi+u(-.7,.7)))
    rms = lambda x: np.sqrt(np.mean(x*x))
    blue *= p/rms(blue)
    sat = 97.5 + 1.1*wave(u(31,50)) - dip*np.exp(-.5*((T-u(24,39))/u(5,9))**2)
    anchors = np.array([u(1.23,1.5), u(.45,.69)])
    ref = np.array([blue*np.interp(sat,[80,100],anchors),2*blue,blue])
    k = find_peaks(blue, distance=9, prominence=.25*blue.std())[0]
    beats = k + .5*(blue[k-1]-blue[k+1])/(blue[k-1]-2*blue[k]+blue[k+1])
    tracks = np.array([[x[c-w:c+w].mean() for c in C]
                       for x,w in zip([heart,resp,sat],[90,210,60])])

    def smooth(m, width):
        x = gaussian_filter1d(rng.normal(size=(m,N)),width,axis=1)
        return x/x.std(axis=1,keepdims=True)
    for attempt in range(500):
        pos = rng.permutation(np.indices((5,5)).reshape(2,-1).T/2-1)
        gains = u(.48,1.52,(25,1))*u(.81,1.19,(25,3))
        damage = np.zeros((25,N,3))
        good = np.ones((25,N),bool)
        for _ in range(bursts):
            a = rng.integers(N)
            length = rng.integers(30,115)
            row = rng.integers(25)
            sl = slice(a,a+length)
            x = gaussian_filter1d(rng.normal(size=length),u(1,5))
            damage[row,sl] += (x/x.std())[:N-a,None]*u(-.026,.026,3)
            good[row,sl] = False
        for a in rng.choice(np.arange(0,N-24,60),drops,replace=False):
            rows = rng.choice(25,13,replace=False)
            good[rows,a:a+25] = False
            damage[rows,a:a+25] += rng.normal(0,.014,(13,25,3))
        m = good.sum(axis=0)
        bad = np.flatnonzero(m<13)
        if (good.mean()<.72 or m.min()<3 or len(bad)>130 or
            max(map(len,np.split(bad,np.where(np.diff(bad)>1)[0]+1)))>45):
            continue
        design = np.column_stack([np.ones(25),pos])
        basis = gains[:,:,None]*np.array([[1,0],[0,2/np.sqrt(5)],[0,1/np.sqrt(5)]])
        basis -= basis.mean(axis=1,keepdims=True)
        residual = np.zeros_like(damage)
        edges = np.r_[0,1+np.where(np.any(np.diff(good),axis=0))[0],N]
        for a,b in [(-1,0),*zip(edges[:-1],edges[1:])]:
            rows = np.ones(25,bool) if a<0 else good[:,a]
            count = rows.sum()
            if count<13:
                continue
            q = np.linalg.qr(design[rows])[0]
            z = basis[rows].reshape(count,6)
            z = (z-q@(q.T@z)).reshape(-1,2)
            if np.linalg.svd(z,compute_uv=False)[-1] < (.08 if a<0 else .05)*np.sqrt(count):
                break
            if a>=0:
                residual[rows,a:b] = (z@np.stack([ref[0,a:b],np.sqrt(5)*blue[a:b]])).reshape(count,3,-1).transpose(0,2,1)
        else:
            drift = .036*smooth(25,85)
            gray = shade*p*smooth(25,4)[:,:,None]
            tint = gray*u(-.04,.04,(25,1,3))
            read = rng.normal(size=damage.shape)*u(.22,1,(25,1,3))*noise*.001
            if abs(drift).max()>.19 or rms(tint)>.07*p or rms(read)>.55*p:
                continue
            nominal = gains[:,None]*ref.T
            field = (design@smooth(9,2).reshape(3,-1)).reshape(damage.shape)*.005
            err = nominal*drift[:,:,None]+gray+tint+read+field+damage
            if abs((err*residual).sum())>.03*(residual**2).sum():
                continue
            return (nominal+err,gains,pos,anchors,C), (ref,beats,tracks)
    raise RuntimeError('sampling exhausted')

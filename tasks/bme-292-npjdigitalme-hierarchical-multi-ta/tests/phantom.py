"""Synthetic independent stride and field walk at four instrument sites."""
import numpy as np
from scipy.spatial.transform import Rotation

# cadence, modulation, limb lag, mount, gap length, noise, motion burst, asymmetry
REGIMES = [
    (.74,.14,1.2,.24,65,.10,25,.24),  # slow asymmetric
    (1.16,.12,.8,.19,55,.13,28,.08),  # fast impacts
    (.95,.24,1.1,.21,60,.11,22,.10),  # pace changes
    (.84,.17,2.2,.21,64,.10,20,.31),  # side lag
    (.91,.14,.9,.38,50,.09,21,.12),   # rotated mounts
    (1.03,.12,1.3,.22,104,.09,18,.14),# telemetry loss
    (.97,.12,.8,.16,48,.20,24,.08),   # vibration
    (.88,.16,1.1,.25,48,.10,54,.16),  # strap knocks
    (.79,.21,1.4,.30,80,.12,29,.28),  # slow drift
    (1.10,.16,1.6,.27,73,.14,30,.17), # uneven fast
    (.92,.19,1.8,.32,89,.13,32,.21),  # combined
    (.82,.14,1.1,.22,71,.15,38,.19),  # tremulous
]
N = 600
def pulse(p, center, width):
    x = (p-center+.5)%1-.5
    return np.exp(-.5*(x/width)**2)

def trace(site, p, speed, amp, shift, shape, tremor):
    # Orientation in a sagittal swing with coupled roll and heading.
    foot = site>=2
    q = p + shift + (.5 if site==3 else 0)
    a = q*(2*np.pi)
    s,c = np.sin,np.cos
    def vec(x,y,z):
        return np.stack([x,y,z], -1)
    if foot:
        angle = vec(.08*s(a+.2)+.035*s(2*a), .65*pulse(q,.70,.074)-.40*pulse(q,.91,.058),
                    .11*c(a)+.06*s(2*a+.4))
        def acc(q):
            return vec(5*s(a+1.1)+6*s(2*a)+9*pulse(q,.62,.04)-10*pulse(q,.96,.04),
                       2.5*c(a)+2*s(3*a+.7)+4*pulse(q,.98,.03),
                       4*c(a)+20*pulse(q,.985,.022)-9*pulse(q,.84,.055)-4*pulse(q,.59,.06))
        lin = acc(q)
    else:
        h = .72 if site==0 else 1.
        angle = h*vec(.055*s(a+.4)+.022*s(2*a),.04*s(2*a+.6)+.022*c(a),.088*s(a)+.017*c(3*a))
        lin = h*vec(1.35*s(2*a+.7)+.5*c(a)+.48*c(4*a),1.46*s(a)+.51*s(3*a+.6),
                    2.05*c(2*a)+.73*s(4*a)+.7*pulse(2*q,.02,.05))
    b = np.arange(1,5)
    harmonics = s(a[:,None]*b+shape[0])
    angle = (angle + harmonics@shape[1:4].T*.006)*amp[:,None]
    lin = (lin + harmonics@shape[4:].T*(.34 if foot else .13))*amp[:,None]
    rot = Rotation.from_euler('xyz',angle)
    g = rot.inv().apply([0,0,9.81])
    # Central angular velocity in the local frame, one-sided at field boundaries.
    w = (rot[:-1].inv()*rot[1:]).as_rotvec()*100
    gyro = np.vstack((w[0],.5*(w[:-1]+w[1:]),w[-1]))
    gyro += tremor[:,None]*np.array([.055,.085,.04])*(3 if foot else 1)
    lin = rot.inv().apply(lin)*speed[:,None]**1.55
    return np.c_[lin+g,lin,gyro]

def subject(seed, regime, index):
    r = np.random.default_rng([seed, regime, index])
    rate,mod,lag,mount,gap,noise,burst,asym = REGIMES[regime]
    t = np.arange(N)/100
    def wave(lo,hi):
        return np.sin(2*np.pi*(t*r.uniform(lo,hi)+r.random()))
    speed = rate*(1+mod*(.69*wave(.18,.46)+.31*wave(.56,.93))) * r.uniform(.96,1.04)
    phase = r.random()+np.cumsum(speed)/100
    cal, clean, obs = [],[],[]
    for k in range(4):
        shape = r.normal(size=(7,4))
        shift = r.uniform(-.03,.03)
        strength = r.uniform(.86,1.14)*(1-asym if k==2+index%2 else 1)
        p = np.arange(-1,101)/100
        cal.append(trace(k,p,np.ones(102),np.full(102,strength),shift,shape,np.zeros(102))[1:-1])
        drift = .01*lag*wave(.24,.62)
        amp = strength*(1+.095*wave(.18,.55)+.052*wave(.6,1)+r.uniform(-.07,.07))
        tremor = wave(4,7)*(.88 if regime==11 else .22)*(.6+.4*wave(.5,1))
        x = trace(k,phase+drift,speed,amp,shift,shape,tremor)
        clean.append(x)
        def axis():
            v = r.normal(size=3)
            return v/np.linalg.norm(v)
        slip = np.tanh((t-r.uniform(1.5,4.5))*r.uniform(2,9))
        rot = Rotation.from_rotvec(mount*(axis()*r.uniform(.6,1.25)+.36*slip[:,None]*axis()
                                       +.18*wave(.14,.31)[:,None]*axis())).as_matrix()
        y = np.einsum('tij,tkj->tki',rot,x.reshape(N,3,3))
        scales = np.array([3.,3.,1.3]) if k>=2 else np.array([1.05,1.05,.32])
        y += noise*scales[None,:,None]*(r.normal(size=y.shape)+.45*r.normal(size=(1,3,3)))
        for _ in range(3):
            size = r.integers(burst//2,burst+1)
            i = r.integers(0,N-size+1)
            block = y[i:i+size]
            d = r.normal(size=(1,3,3))+r.normal(size=block.shape)*.65
            block += d*scales[None,:,None]*r.uniform(1.1,2.5)
        for j in range(3):
            size = r.integers(gap//2,gap+1)
            i = r.integers(0,N-size+1)
            y[i:i+size, (slice(None) if j<2 else r.integers(3))] = np.nan
        obs.append(y.reshape(N,9))
    return tuple(np.concatenate(s,axis=1) for s in (cal,obs,clean))

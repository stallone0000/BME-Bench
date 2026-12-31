"""Seeded spatial interference EMG phantom. Units before quantization are uV."""
import numpy as np
from scipy.signal import butter, sosfilt

# row excursion, recruitment loss, electrode noise, motion, bad contacts,
# spastic bursts, broadening, minimum rise ticks, simultaneous probability
REGIMES = [
 (1,.09, 7,120,1,.12,1.0, 9,.65),
 (2,.10, 6, 80,0,.12,1.0,10,.60),
 (1,.17, 8, 70,1,.14,1.1, 9,.75),
 (1,.09,12, 70,1,.15,1.0,10,.60),
 (1,.08, 7,240,1,.14,1.0, 9,.60),
 (1,.09, 7, 80,3,.13,1.0,10,.60),
 (1,.09, 7, 90,1,.32,1.0,10,.60),
 (1,.08, 7, 80,1,.12,1.4,10,.65),
 (1,.10, 7,100,1,.14,1.0, 6,.65),
 (1,.09, 7, 90,1,.12,1.1, 9,.95),
 (2,.12, 8,135,2,.15,1.0,10,.75),
 (1,.13, 9,140,1,.20,1.2, 8,.80),
]


def path(rng, fast, mix, training):
    # Each hold includes independent excursions from neutral or a previous pose.
    prev = np.zeros(4)
    rows = [prev]*12
    for i in range(8 if training else 13):
        dst = np.zeros(4)
        if training:
            dst[i % 4] = 1 if i < 4 else rng.uniform(.52,.84)
        else:
            k = 1 + int(rng.random() < mix)
            if k == 2 and rng.random() < .38:
                k = 3
            dst[rng.choice(4, k, replace=False)] = rng.uniform(.36,.98,k)
            dst *= min(1., 2.12/dst.sum())
        for goal in [dst, np.zeros(4)]:
            n = 11 if training else rng.integers(fast, fast+9)
            for f in np.arange(1,n+1)/n:
                rows.append(prev + (goal-prev)*(.5-.5*np.cos(np.pi*f)))
            prev = goal
            rows.extend([goal]*(14 if training else rng.integers(8,22)))
            if not training and goal is dst and i < 12 and rng.random() < .33:
                break
    return np.array(rows)


def noise(rng, n, d, lo=65, hi=340):
    coeff = butter(3, [lo,hi], btype='bandpass', fs=2000, output='sos')
    x = sosfilt(coeff, rng.normal(size=(n,d)), axis=0)
    return x/x.std(axis=0)


def subject(seed, group, index):
    rng = np.random.default_rng([seed,group,index])
    shift, loss, floor, motion, off, tonic, width, fast, mix = REGIMES[group]
    mains = (50,60)[index % 2]
    # Two interfering motor pools per digit. Biphasic volume-conducted fields
    # vary in angular centre, depth, longitudinal attenuation and polarity.
    angle = np.arange(16)[None,:]
    centres = rng.uniform(0,16) + rng.permutation([0,2.7,5.6,8.4])
    fields = []
    for c in centres:
        for j in range(2):
            centre = c + j*1.5 + rng.uniform(-.48,.48)
            d = (angle-centre+rng.normal(0,.26,(2,1))+8)%16-8
            w = width*rng.uniform(1.05,1.8)
            m = np.exp(-.5*(d/w)**2) * (1-.53*(d/w)**2)
            m *= rng.uniform(.65,1.2,(2,1))*rng.choice([-1.,1.],(2,1))
            m *= rng.normal(1,.17,(2,16))
            fields.append(m.ravel()*rng.uniform(80,128))
    fields = np.stack(fields)
    gains = rng.uniform(.86,1.14,32)
    spasm = rng.normal(size=(2,32))*28

    def synth(y, live):
        t = len(y)
        n = 72*t
        clock = np.arange(n)/2000
        carrier = noise(rng,n,8)
        env = y.repeat(2,axis=1)
        if live:
            phase = np.linspace(0,1,t)[:,None]
            env *= 1-loss*phase + .07*np.sin(phase*9+rng.uniform(0,6,8))
        source = carrier * env.repeat(72,axis=0)
        x = (source@fields).reshape(t,72,2,16)
        if live:
            sign = rng.choice([-1,1])
            cuts = (np.array([.15,.40,.72,.88])*t + rng.integers(-25,26,4)).astype(int)
            for seg,delta in zip(np.split(x,cuts),[0,sign,sign*shift,0,-sign]):
                seg[:] = np.roll(seg,delta,axis=-1)
        x = x.reshape(n,32)
        if live:
            # Intermittent involuntary activity unrelated to voluntary drives
            extra = noise(rng,n,2)@spasm
            for _ in range(9):
                start = rng.integers(n-2000)
                x[start:start+2000] += tonic*extra[start:start+2000]*np.hanning(2000)[:,None]
            for _ in range(12):
                a = rng.integers(n-640)
                ch = rng.integers(32)
                x[a:a+640,ch] += motion*noise(rng,640,1,12,35).ravel()*np.hanning(640)
            for ch in rng.choice(32, off,replace=False):
                a = rng.integers(n//2)
                x[a:a+n//2,ch] *= .02
            x *= 1 + np.linspace(0,1,n)[:,None]*rng.normal(0,.10,32)
        x *= gains
        x += floor*noise(rng,n,32,15,480)
        x += np.sin(2*np.pi*mains*clock[:,None]+rng.uniform(-.3,.3,32))*rng.uniform(6,32,32)
        wire = np.zeros((n,38),dtype='>i2')
        wire[:,:32] = np.clip(np.rint(x/.286),-32768,32767)
        return wire.reshape(t,-1).view(np.uint8)

    guide = path(rng, fast, mix, True)
    cal = synth(guide,False)
    target = path(rng,fast,mix,False)
    return mains,cal,guide,synth(target,True),target

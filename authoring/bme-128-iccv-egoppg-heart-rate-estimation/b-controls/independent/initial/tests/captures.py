import numpy as np
from scipy.signal import butter, sosfiltfilt

REGIMES = ('rest', 'slow', 'effort', 'crossing', 'lag', 'tilt',
           'glare', 'blink', 'illumination', 'quadratic', 'drift', 'vibration')


def capture(r, j):
    fs = (10, 30)[j % 2]
    rng = np.random.default_rng([8273559, r, j])
    u = rng.uniform
    n = fs * 60
    t = np.arange(n) / fs
    tau = 2*np.pi
    def wave(f):
        return np.sin(tau*f*t + u(0, tau))
    def phase(bpm):
        return u(0,tau) + tau*np.r_[0, np.cumsum(bpm[:-1])]/(fs*60)
    def z(a):
        return (a-a.mean())/a.std()
    base = (u(48,57) if r==1 else u(125,137) if r==2 else u(68,109))
    bpm = base + u(2,6)*wave(.022) + u(.35,1.2)*wave(u(.16,.26))
    if r==1:
        bpm = np.maximum(44,bpm)
    if r in (2,3,10):
        bpm += (19 if r==2 else 12)*np.tanh((t-u(24,36))/5)
    p = phase(bpm)
    pulse = (1+.09*wave(.19)+.06*wave(.045))*(np.sin(p)+u(.09,.18)*np.sin(2*p+.7)+.04*np.sin(3*p))
    walk = base + np.linspace(15,-15,n) if r==3 else u(60,132)+7*wave(.036)
    m = phase(walk)
    axes = np.array([np.sin(m), np.cos(m+.4*wave(.09)), wave(u(.8,2.2))])
    axes += rng.normal(size=(3,n))*(.85 if r==11 else .42)
    axes *= (.8+.25*wave(.05))
    imu = (axes + rng.normal(0,.003,axes.shape)).T + [0.,9.81,0.]
    delay = int(np.floor(fs*(.15 if r==4 else u(0,.08))))
    a,b,c = [z(np.roll(v,delay)) for v in axes]
    move = .7*a-.4*b+.5*c
    if r==9:
        move += .47*z(a*a)
    if r==10:
        move += .45*wave(.018)*b
    strength = [.23,.35,.45,.55,.68,.38,.44,.48,.4,.56,.7,1.15][r]
    shared = z(move)*strength*pulse.std()
    y,x = np.indices((16,40))
    side = x//20
    X = (x%20-9.5)/10
    Y = (y-7.5)/8
    trim = abs(X)>.9
    slope = .42 if r==5 else .14
    eye = ((X-u(-.16,.16))/.55)**2+((Y-slope*X-u(-.12,.12))/.36)**2 < 1
    dc = u(2100,2600)*(1+.11*Y-.05*X+.04*side+rng.normal(0,.025,X.shape))
    dc[eye] *= .47
    dc[trim] = 1800
    amp = u(.0076,.009)*(1+.09*Y+.07*X+u(-.08,.08)*(2*side-1))
    amp[eye|trim] = 0
    def field(v):
        return v[:,None,None]
    optical = -field(pulse)*amp - field(np.gradient(pulse)*fs)*amp*(side-.5)*.001
    optical += .008*(~trim)*(field(shared)+.32*field(a)*X+.25*field(b)*Y+
                              .22*field(c)*(side-.5))
    optical += field(.07*wave(.37))*eye
    for _ in range(14 if r==7 else 4):
        optical += field(.45*np.exp(-((t-u(1,59))/.105)**2))*eye
    for _ in range(9 if r==6 else 2):
        spot = ((x-u(2,37))**2+(y-u(1,14))**2<5)&~trim
        optical += field(.38*np.exp(-((t-u(1,59))/.32)**2))*spot
    light = 1+.03*wave(.083)+(.042 if r==8 else .007)*wave(u(.85,2.25))
    raw = dc*(1+optical)*field(light)
    raw += rng.normal(size=raw.shape)*np.sqrt(raw/2000)*(.95 if r==11 else .65)
    return raw.round().clip(0,4095).astype('uint16'), imu, fs, pulse, bpm


def errors(bvp, rates, imu, fs, pulse, bpm):
    sos = butter(4,[.5,2.8],fs=fs,btype='bandpass',output='sos')
    def standard(x):
        v = x[3*fs:57*fs]
        return (v-v.mean(axis=0))/v.std(axis=0)
    e = standard(bvp)-standard(sosfiltfilt(sos,pulse))
    acc = sosfiltfilt(sos,imu,axis=0)
    motion = max(abs(e @ standard(np.roll(acc,k,axis=0))).max()/e.size
                 for k in range(-fs//5,fs//5+1))
    d = rates - [bpm[(h-2)*fs:(h+2)*fs].mean() for h in range(4,58,2)]
    return np.array([np.sqrt(np.mean(e**2)),
                     np.percentile(np.sqrt(np.mean(e.reshape(18,-1)**2,axis=1)),90),
                     motion, abs(d).mean(),abs(np.diff(d)).mean()])

"""Private retrospective polar B-mode cine generator."""
import numpy as np
from scipy.ndimage import gaussian_filter as blur, map_coordinates
from scipy.special import expit

# contraction, drift, strain, decorrelation, shadow, speed, valve, transient, torsion
profiles = [
    (1,1,.8,1,1,1,1,0,.5),
    (.8,1.6,.8,1,.9,1,1,0,.8),
    (1.17,.65,.95,.95,.8,1.14,1,0,.6),
    (.8,.9,.8,1.16,.8,1,1,0,.8),
    (.85,.8,.8,.93,1.6,.95,1,0,.8),
    (.9,.7,.8,.94,.7,1.23,1.12,1,.6),
    (.8,.8,.85,.96,1,1.04,1.15,2,.7),
    (.85,.8,1,1,1,1,1,3,1.38),
]
H = W = 96
Y,X = np.indices((H,W), dtype=float)
def anatomy(reg,seed,steps=18):
    rng = np.random.default_rng(seed)
    u = rng.uniform
    def field(s):
        f = blur(rng.normal(size=X.shape),s)
        return f / f.std()
    c,d,f,n,a,b,v,j,q = profiles[reg]
    # Polar sector, apical view. Long and short axes vary across subjects.
    cx,cy = u(36,60),u(40,48)
    sy = u(24,29)
    sx = 13 + seed[2]%4 + u(0,1)
    x,y = (X-cx)/sx, (Y-cy)/sy
    x = x*(1+.19*y) + u(-.22,.22)*y
    radius = np.hypot(x,y) + .03*field(5)
    wall = expit((radius-.98)*38)*expit((1.3-radius)*35)*expit((.87-y)*35)
    side = np.hypot((x+1.76)*1.34,y+.06)
    rv = np.exp(-((side-1)/.145)**2)*expit((.75-y)*20)
    atrium = np.hypot(x*1.14,(y-1.52)*1.6)
    la = np.exp(-((atrium-1)/.13)**2)*expit((y-.95)*18)
    cavity = expit((1-radius)*25)*expit((.87-y)*20)
    pap = np.exp(-((abs(x+.12)-.58)/.095)**2-((y-.23)/.26)**2)
    tissue = np.maximum.reduce([wall,rv*.8,la*.8,.7*pap])
    fascia = np.exp(-((radius-1.4)/.044)**2)*expit(-y*5)
    # Correlated quadrature return, log envelope on a 60 dB window.
    env = np.hypot(field((.74,1.32)),field((.74,1.32)))
    scatter = (20*np.log10(.16+env)-2.7)/60
    level = .29+.38*tissue-.16*cavity+.32*fascia+.04*field(6)
    static = blur(level+(.72+.52*tissue)*scatter,(.42,.58))
    def leaflet(theta):
        r = (y-.85)*sy + theta*(1-abs(x)*1.5)
        return .41*np.exp(-.5*(r/1.12)**2)*expit((.65-abs(x))*38)
    static += leaflet(0)
    static = static.clip(0,1)
    yield static
    # Smooth material motion with off-axis translation, regional strain and twist.
    fx,fy = field(16),field(16)
    rx,ry,rot = rng.choice([-1,1],3)
    phase = u(0,6.28)
    shade = cx+rng.choice([-1,1])*sx
    onset,width = u(28,42),u(4.2,6.5)
    innovation = field((.95,1.55))
    for t in range(1,steps+1):
        z = t*b*.235
        if j==1: z += .41*expit((t-8)*3)
        beat = (1-np.cos(z))*.5
        sway = np.sin(.67*z+phase)-np.sin(phase)
        g = np.exp(-.45*(x*x+y*y))
        dx = d*rx*2.2*np.sin(.81*z) + c*beat*6.1*x*g + f*fx*np.sin(z)*1.12
        dy = d*ry*1.37*sway + c*beat*4.8*y*g + f*fy*beat*1.33
        dx += q*rot*2.4*y*g*np.sin(z)
        dy -= q*rot*1.73*x*g*np.sin(z)
        # Stratify abrupt probe corrections within each subject cohort.
        if j==2 or (j==0 and seed[2]%3==0):
            step = (1.02+.06*(seed[2]%5)) if j==2 else .90
            dx += rx*step*expit((t-7-seed[2]%5)*5)
        if j==3: dy -= 1.6*np.exp(-((t-11)/2.5)**2)
        if j==0: dx += .60*np.sin(t*.85+phase)-.60*np.sin(phase)
        valve = 4.1*v*np.sin(z)*(.85+.15*np.cos(3*z))
        ref = static + leaflet(valve) - leaflet(0)
        frame = map_coordinates(ref,[Y+dy,X+dx],order=1,mode='nearest')
        innovation = .82*innovation + .57236*field((.95,1.55))
        frame += n*(.009+.012*beat)*innovation
        frame -= a*.11*np.exp(-.5*((X-shade-4*np.sin(z))/width)**2)*expit((Y-onset)/6)*beat
        frame += .022*np.sin(z*1.7)*(Y/96+.4) + .005*rng.normal(size=X.shape)
        yield frame.clip(0,1)

def cine(reg,seed):
    rng = np.random.default_rng([*seed,601])
    u = rng.uniform
    switch = sorted([rng.integers(4,8),rng.integers(11,16)])
    sign = rng.choice([-1,1])
    drift = rng.choice([-1,1])
    gate = u(20,76)
    centre = u(15,81)
    for t,clean in enumerate(anatomy(reg,seed)):
        if not t:
            yield clean, clean
            continue
        if t == 1 or t in switch:
            sign *= -1
            offset = sign*u(.062,.110)
            slope = rng.choice([-1,1])*u(.037,.088)
            scale = 1 + rng.choice([-1,1])*u(.13,.29)
            polarity = rng.choice([-1,1])
        # Fast path. Front-end recovery, compression and TGC steps in log domain.
        shift = offset + .013*np.sin(t*.65) + rng.normal(0,.018,W)
        ramp = slope + rng.normal(0,.013,W)
        fast = .30 + (scale + .025*np.sin(t*.44))*(clean-.30)
        fast += shift + ramp*(Y-47.5)/47.5
        fast += rng.normal(0,.006,X.shape)
        # Local clutter or signal suppression, clustered but stochastic across beams.
        hit = rng.random(W)<(.085+.56*np.exp(-.5*((X[0]-centre-9*np.sin(t*.35))/12)**2))
        mid = gate + drift*9*np.sin(t*.48) + rng.normal(0,8,W)
        fast += hit*polarity*u(.11,.24,W)*np.exp(-.5*((Y-mid)/u(3,8,W))**2)
        yield clean, fast.clip(0,1)

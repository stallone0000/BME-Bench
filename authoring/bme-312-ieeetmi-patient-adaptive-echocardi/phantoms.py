"""Private retrospective polar B-mode cine generator."""
import numpy as np
from scipy.ndimage import gaussian_filter as blur, map_coordinates
from scipy.special import expit

# contraction, drift, strain, decorrelation, shadow, speed, valve, transient, torsion
profiles = [
    (1,1,.7,1,1,1,1,0,.5),
    (.65,1.7,.8,.8,.9,1,1,0,.8),
    (1.25,.6,1,.9,.6,1.15,.9,0,.6),
    (.8,.9,.7,1.45,.7,.95,.7,0,.8),
    (.8,.8,.8,.85,2,.95,1,0,.8),
    (.9,.7,.8,.8,.7,1.35,1.1,1,.6),
    (.7,.8,.8,.9,.9,1.1,1.85,0,.7),
    (.8,.6,1.5,1,.8,.9,1,0,.6),
    (.85,.9,.8,1,.9,.95,1,2,.7),
    (.9,.9,.9,.9,.9,1,1,0,1.6),
    (1,.8,.9,1,1,1,.9,3,.9),
    (.75,1,.9,.95,1.2,1.1,1,4,.7),
]
H = W = 96
Y,X = np.indices((H,W), dtype=float)
def cine(reg,seed,steps=18):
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
        if j==2: dx += rx*1.5*expit((t-9)*5)
        if j==3: dy -= 1.6*np.exp(-((t-11)/2.5)**2)
        if j==4: dx += .95*np.sin(t*.85)
        valve = 4.1*v*np.sin(z)*(.85+.15*np.cos(3*z))
        ref = static + leaflet(valve) - leaflet(0)
        frame = map_coordinates(ref,[Y+dy,X+dx],order=1,mode='nearest')
        innovation = .82*innovation + .57236*field((.95,1.55))
        frame += n*(.009+.012*beat)*innovation
        frame -= a*.11*np.exp(-.5*((X-shade-4*np.sin(z))/5)**2)*expit((Y-34)/6)*beat
        frame += .022*np.sin(z*1.7)*(Y/96+.4) + .005*rng.normal(size=X.shape)
        yield frame.clip(0,1)

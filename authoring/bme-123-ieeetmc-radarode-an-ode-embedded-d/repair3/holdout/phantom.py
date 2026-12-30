"""Independent forward simulation, sampled at 200 Hz."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

REGIMES = ('steady','accelerating','alternating','brady','tachy','sweep',
           'motion','bursts','echo','collision','weak','combined')


def record(k, j):
    rng = np.random.default_rng([319765807, k, j])
    u, normal = rng.uniform, rng.standard_normal
    i = np.arange(32)
    phase = u(-np.pi, np.pi)
    rr = 166 + 21*np.sin(.34*i+phase) + u(-9,9,32)
    if k == 1:
        rr = np.linspace(235,105,32) + u(-4,4,32)
    if k == 2:
        rr = 164 + (-1.)**i*47 + u(-12,12,32)
    if k == 3:
        rr = u(207,235,32)
    if k == 4:
        rr = u(105,124,32)
    if k >= 9:
        rr = u(113,216,32)
    r = (90 if j == 0 else 135 if j == 1 else u(91,134)) + np.r_[0, np.cumsum(rr[:31].clip(105.01,234.99))]
    n = int(np.ceil(r[-1])) + (125 if j == 0 else 159 if j == 1 else rng.integers(130,155))
    s = .42*np.sin(.29*i+phase) + u(-.33,.33,32)
    d = .49*np.cos(.22*i-phase) + u(-.34,.34,32)
    if k == 2:
        s += .19*(-1.)**i
    if k == 5:
        s[[3,17]], d[[9,22]] = [-1,1], [1,-1]
    p = (.96 if k == 5 else .70)*np.sin((.269 if k == 5 else .18)*i+phase)
    g = u(.75, .99,32) if k == 10 else u(.86,1.25,32)
    lag = np.arange(-32,33)

    def mode():
        w = u(.43,.86,(50,1))
        width = u(5,9,(50,1))
        return normal((50,1))*np.cos(w*lag+u(-np.pi,np.pi,(50,1)))*np.exp(-.5*(lag/width)**2)

    common = mode()
    kernel = np.empty((2,2,50,65))
    for b in range(2):
        a = mode() + .55*common
        h = mode()
        norm = u(70,76)
        kernel[b,0] = a*norm/np.linalg.norm(a)
        kernel[b,1] = (-1)**b*u(.33,.52)*kernel[b,0] + h*(.46*norm/np.linalg.norm(h))

    sigma = rng.permutation(np.linspace(.38,2.35,50))[:,None]
    loading = normal((50,4))
    def background(m):
        t = np.arange(m)
        env = .27 + (4.93 if k in (6,11) else 2.9)*(.5+.5*np.sin(
            u(.002,.017,(4,1))*t+u(0,6.28,(4,1))))
        motion = gaussian_filter1d(normal((4,m)),1.5,axis=1)*env
        resp = u(.25,2)*normal((50,1))*np.sin(u(.005,.014)*t+u(0,6.28))
        return sigma*normal((50,m)) + loading@motion + resp
    quiet, x = background(1600), background(n)

    def add(b, center, gain, angle):
        packet = gain*(kernel[b,0]+angle*kernel[b,1])
        base = int(np.floor(center))
        for shift, wt in ((0,1-(center-base)), (1,center-base)):
            at = lag+base+shift
            ok = (at>=0)&(at<n)
            x[:,at[ok]] += wt*packet[:,ok]

    for m in i:
        c = r[m]+15-5*s[m]+2*d[m]
        gap = 56+12*d[m]-5*s[m]
        add(0,c,g[m]*(1+.36*s[m]),p[m])
        add(1,c+gap,.70*g[m]*(1-.36*s[m]),p[m])
        if rng.random() < (0,.1,.15,.2,.1,.12,.15,.12,.85,.55,.08,.45)[k]:
            delay = np.clip(gap+u(-1,1),43,68) if k == 9 else u(43,68)
            add(0,c+delay,u(.32,.82),u(-1,1))
    for _ in range(20 if k in (7,11) else 5):
        start = rng.integers(0,n-40)
        x[rng.choice(50,4,replace=False),start:start+41] += u(3,6)*normal((4,41))
    assert np.max(abs(np.diff(p))) <= .27 and 125 <= n-r[-1] <= 160
    return (x,quiet,kernel), np.column_stack((r,s,d))

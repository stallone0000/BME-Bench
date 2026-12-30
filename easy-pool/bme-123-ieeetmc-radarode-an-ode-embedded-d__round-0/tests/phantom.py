import numpy as np
from scipy.ndimage import gaussian_filter1d

NAMES = ('drift','short_rr','long_rr','alternans','weak_primary','weak_secondary',
         'motion_surge','receiver_bursts','echo_lock','echo_sweep','ectopy','mixed')

def record(k, j):
    rng = np.random.default_rng([716529, k, j])
    u, normal = rng.uniform, rng.standard_normal
    q = np.arange(32)
    phase = u(0, 6.28)
    rr = u(133, 204, 31)
    if k == 1: rr = u(105, 132, 31)
    if k == 2: rr = u(201, 235, 31)
    if k == 3: rr = np.where(q[1:]%2, 124., 212.) + u(-12,12,31)
    if k == 10: rr[::5], rr[1::5] = 105, 235
    if k == 11: rr = 169 + 49*np.cos(q[1:]*.22) + u(-14,14,31)
    r = np.r_[90 if j==0 else 135 if j==1 else u(90,135), rr].cumsum()
    n = int(np.ceil(r[-1]+(125 if j==0 else u(126,159))))
    s = .43*np.sin(.36*q+phase) + u(-.38,.38,32)
    d = .41*np.cos(.28*q-phase) + u(-.39,.39,32)
    if k == 3: s = .61*(-1.)**q + .4*s
    if k in (4,5): s = (1 if k==5 else -1)*.46 + .52*s
    if k == 10: d[::5] = np.where(s[::5]>0,-1,1)
    g = u(.85,1.23,32)
    g[j] = .75 if j%2 else 1.25
    p = .83*np.sin(.218*q+phase)+u(-.035,.035,32)
    if k==0: p = np.linspace(-1,1,32)*(-1)**j
    assert max(abs(np.diff(p))) <= .27
    t = np.arange(-32,33)
    def mode():
        return (normal((50,1))*np.cos(u(.43,.86,(50,1))*t+u(0,6.28,(50,1)))
                *np.exp(-.5*(t/u(5,9,(50,1)))**2))
    def unit(x): return x / np.linalg.norm(x)
    shared = unit(mode())
    kernel = np.empty((2,2,50,65))
    for b in range(2):
        size = u(71,76)
        base = size*unit(unit(mode())+.45*shared)
        kernel[b] = base, (-1)**(b+j)*u(.33,.52)*base+.46*size*unit(mode())
    sig = np.exp(u(np.log(.38),np.log(2.59),(50,1)))
    mix = normal((50,4))
    def background(length):
        time = np.arange(length)
        env = .55+(4.65 if k in (6,11) else 2.4)*(.5+.5*np.cos(
            time*u(.003,.023,(4,1))+u(0,6.28,(4,1))))
        motion = gaussian_filter1d(normal((4,length)),1.5,axis=1)*env
        breath = normal((50,1))*u(.25,2)*np.sin(time*u(.005,.014)+u(0,6.28))
        return sig*normal((50,length))+mix@motion+breath
    x, quiet = background(n), background(1600)
    def add(b,c,a,h):
        start = int(c)-32
        packet = a*(kernel[b,0]+h*kernel[b,1])
        for offset,weight in enumerate([1-c%1,c%1]):
            lo = start+offset
            m = min(65,n-lo)
            x[:,lo:lo+m] += weight*packet[:,:m]
    for i in q:
        c = r[i]+15-5*s[i]+2*d[i]
        lag = 56+12*d[i]-5*s[i]
        add(0,c,g[i]*(1+.36*s[i]),p[i])
        add(1,c+lag,.7*g[i]*(1-.36*s[i]),p[i])
        if k in (8,9,11) or rng.random()<.32:
            delay = np.clip(lag,43,68) if k==8 else 43+25*i/31 if k==9 else u(43,68)
            add(0,c+delay,u(.32,.82),u(-1,1))
    for i in range(20 if k in (7,11) else 7):
        lo = int(r[i]) if k==7 else rng.integers(n-40)
        x[rng.choice(50,4,replace=False),lo:lo+41] += u(3,6)*normal((4,41))
    return x, quiet, kernel, np.column_stack((r,s,d))

"""Coded calibration and continuous-load chest phantom."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

SEED = 245720242
NAMES = ('recovery', 'alternans', 'reflection', 'reposition')
SESSIONS = 40
SWITCH = ((0,1,2,3,4), (0,2), (1,3), (0,4))


def session(k, j):
    rng = np.random.default_rng([SEED, k, j])
    u, normal = rng.uniform, rng.standard_normal
    t = np.arange(-32,33)

    def mode():
        return (normal((50,1))*np.cos(u(.43,.86,(50,1))*t+u(0,6.28,(50,1)))
                *np.exp(-.5*(t/u(5,9,(50,1)))**2)*(abs(t)<32))

    def unit(x):
        return x / np.linalg.norm(x)

    shared = unit(mode())
    kernel = np.empty((2,2,50,65))
    for b in range(2):
        size = u(71,76)
        base = size*unit(unit(mode())+.55*shared)
        kernel[b] = base, (-1)**(b+j)*u(.33,.52)*base+.46*size*unit(mode())
    derivative = (np.roll(kernel,1,-1)-np.roll(kernel,-1,-1))/2
    gain = np.empty((2,5))
    skew = np.empty_like(gain)
    load = fill = 0.
    phase = u(0,2*np.pi)
    q = np.arange(12)
    for epoch, banks in enumerate(SWITCH):
        i = q+epoch*12
        s = .46*np.sin(.37*i+phase) + u(-.39,.39,12)
        d = .45*np.cos(.29*i-phase) + u(-.4,.4,12)
        rr = u(129,201,11)
        if k==0:
            rr = 123 + 1.95*i[1:] + u(-12,12,11)
            s += .12
        if k==1:
            rr = np.where(q[1:]%2,119.,210.) + u(-11,11,11)
            s = .62*(-1.)**q + .42*s
            d = -.38*(-1.)**q + .65*d
        if k==2:
            rr[::3] = u(108,121,4)
            d[::3] = np.where(s[::3]>0,-.95,.95)
        if k==3:
            s = .40*(-1.)**epoch + .67*s
            rr = u(108,233,11)
        r = np.r_[u(92,132),rr].cumsum()
        n = int(np.ceil(r[-1]+u(126,158)))
        p = u(.68,.95)*np.sin(u(.15,.25)*q+u(0,6.28))+u(-.025,.025,12)
        g = u(.86,1.21,12)
        gain[:,banks] = u(.68,1.32,(2,len(banks)))
        skew[:,banks] = u(-.72,.72,(2,len(banks)))
        h = (kernel + derivative*skew.repeat(10,1)[:,None,:,None])
        h *= gain.repeat(10,1)[:,None,:,None]
        sig = np.exp(u(np.log(.38),np.log(2.59),(50,1)))
        mix = normal((50,4))

        def background(length):
            time = np.arange(length)
            env = .55+(4.65 if k==3 else 2.8)*(.5+.5*np.cos(
                time*u(.003,.023,(4,1))+u(0,6.28,(4,1))))
            motion = gaussian_filter1d(normal((4,length)),1.5,axis=1)*env
            breath = normal((50,1))*u(.25,2)*np.sin(time*u(.005,.014)+u(0,6.28))
            return sig*normal((50,length))+mix@motion+breath

        x, quiet = background(n), background(1600)
        active = np.isin(np.arange(50)//10, banks)
        for center, sign in [(1280,1),(1480,-1)]:
            quiet[active,center-32:center+33] += 1.2*(h[0,0,active]+sign*h[1,0,active])
            bad = rng.choice(50,9,replace=False)
            quiet[bad,center-32:center+33] += u(4,8)*normal((9,65))

        def add(b,c,a,angle):
            start = int(c)-32
            packet = a*(h[b,0]+angle*h[b,1])
            for lo,weight in ((start,1-c%1),(start+1,c%1)):
                length = min(65,n-lo)
                x[:,lo:lo+length] += weight*packet[:,:length]

        for l in q:
            a = .60*s[l]+.30*load+.10*fill
            b = .65*d[l]+.23*fill-.12*load
            c = r[l]+15-5*s[l]+2*d[l]+4*load-3*fill
            delay = 56+12*b-5*a
            add(0,c,g[l]*(1+.36*a),p[l])
            add(1,c+delay,.7*g[l]*(1-.36*a),p[l])
            if k==2 or rng.random()<.55:
                lag = np.clip(delay+u(-2,2),43,68) if k==2 else u(43,68)
                add(0,c+lag,u(.32,.82),u(-1,1))
            load = .78*load+.22*s[l]
            fill = .61*fill+.39*d[l]
        for l in range(11 if k==3 else 8):
            lo = int(r[l]+u(-3,58)) if k==3 or l%2==0 else rng.integers(n-40)
            x[rng.choice(50,4,replace=False),lo:lo+41] += u(3,6)*normal((4,41))
        yield x, quiet, kernel, np.column_stack((r,s,d))

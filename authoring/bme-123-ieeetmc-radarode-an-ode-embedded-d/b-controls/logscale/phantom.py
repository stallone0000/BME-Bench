import numpy as np
from scipy.ndimage import gaussian_filter1d

FAMILIES = ['Recovery', 'Alternans', 'Reflection', 'Reposition']


def groups(i):
    speed = 'Fast' if i % 10 < 4 else 'Long'
    density = 'Dense' if i % 2 else 'Sparse'
    return [FAMILIES[i//40], density, speed, speed+' '+density.lower(), 'Pooled']


def reference(rng):
    u = rng.uniform
    t = np.arange(-32, 33)

    def mode():
        w = u(.43, .86, (50, 1))
        a = rng.normal(size=(50, 1))
        x = a*np.cos(t*w+u(0, 2*np.pi, (50, 1))) * np.exp(-.5*(t/u(5, 9, (50, 1)))**2)
        x[:, [0, -1]] = 0
        return x/np.linalg.norm(x)

    common = mode()
    k = np.empty((2, 2, 50, 65))
    sign = rng.choice([-1, 1])
    for b in range(2):
        x = mode()+.55*common
        norm = u(71, 76)
        k[b, 0] = norm*x/np.linalg.norm(x)
        k[b, 1] = (-1)**b*sign*u(.33, .52)*k[b, 0]+.46*norm*mode()
    return k


def session(i):
    rng = np.random.default_rng([8721041, i])
    u, z = rng.uniform, rng.standard_normal
    f = i//40
    dense, fast = i%2, i%10 < 4
    k = reference(rng)
    shift = np.pad(k, ((0, 0),)*3+((1, 1),))
    deriv = .5*(shift[..., :-2]-shift[..., 2:])
    h = np.empty_like(k)
    L = U = 0.
    phase = u(0, 6.28)
    for e, banks in enumerate(([0,1,2,3,4], [0,2], [1,3], [0,4])):
        for j in banks:
            sl = np.s_[:, :, 10*j:10*j+10]
            gain = u(.68, 1.32, (2, 1, 1, 1))
            delay = u(-.72, .72, (2, 1, 1, 1))
            if f == 3 and j == banks[0]:
                gain[:,0,0,0] = [.68, 1.32][::1-2*(e%2)]
                delay[:,0,0,0] = [-.72,.72]
            h[sl] = gain*(k[sl]+delay*deriv[sl])
        rr = u(108, 148, 11) if fast else u(157, 235, 11)
        if f == 0:
            rr.sort()
            if e % 2:
                rr = rr[::-1]
        if f == 1:
            rr[::2] = 108 if fast else 158
        r = np.r_[rng.choice([90., 135., u(90,135)]), rr].cumsum()
        n = int(np.ceil(r[-1]))+rng.integers(125,160)
        sigma = np.exp(u(np.log(.38), np.log(2.59), (50, 1)))
        load = z((50, 4))
        freq = u(.005, .014)
        amp = u(.25, 2)

        def background(m):
            t = np.arange(m)
            env = 2.87+2.31*np.sin(u(.004,.036,(4,1))*t+u(-np.pi,np.pi,(4,1)))
            motion = gaussian_filter1d(z((4,m)), 1.5, radius=6)
            return sigma*z((50,m))+load@(env*motion)+amp*z((50,1))*np.sin(freq*t+u(-np.pi,np.pi))

        q, x = background(1600), background(n)
        for center, sign in [(1280,1),(1480,-1)]:
            window = q[:, center-32:center+33]
            for j in banks:
                a = slice(j*10,j*10+10)
                window[a] += 1.2*(h[0,0,a]+sign*h[1,0,a])
            m = rng.integers(6,10) if dense else rng.integers(0,4)
            window[rng.choice(50,m,replace=False)] += u(4,8)*z((m,65))

        def add(b,c,a,p):
            j = int(c)
            packet = a*(h[b,0]+p*h[b,1])
            for left, weight in [(j-32,1-(c-j)),(j-31,c-j)]:
                end = min(n,left+65)
                x[:,left:end] += weight*packet[:,:end-left]

        rows = []
        p = (-1.)**e if f == 3 else u(-1,1)
        for l, anchor in enumerate(r):
            if l:
                p = np.clip(p+u(-.29,.29),-1,1)
            t = e*12+l
            alt = (-1)**t
            s = .45*np.sin(.23*t+phase)+(.38*alt if f==1 else .19*z())
            d = .48*np.cos(.29*t-phase)-.21*s+.17*z()
            if f == 0:
                s += .33*alt*np.exp(-l/4)
            s,d = np.clip([s,d],-1,1)
            rows.append([anchor,s,d])
            A = .60*s+.30*L+.10*U
            B = .65*d+.23*U-.12*L
            c = anchor+15-5*s+2*d+4*L-3*U
            g = u(.85,1.22)
            add(0,c,g*(1+.36*A),p)
            add(1,c+56+12*B-5*A,.70*g*(1-.36*A),p)
            if rng.random() < [.22,.34,.86,.42][f]:
                add(0,c+u(43,68),u(.32,.82),u(-1,1))
            L,U = .78*L+.22*s,.61*U+.39*d
        for j in range(rng.integers(8,12) if dense else rng.integers(1,5)):
            start = int(r[j])+rng.integers(-14,66) if j%2 else rng.integers(n-40)
            x[rng.choice(50,4,replace=False),start:start+41] += u(3,6)*z((4,41))
        yield (x,q,k.copy(),12), np.array(rows)

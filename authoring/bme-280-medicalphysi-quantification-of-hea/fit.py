
from numba import njit

# Joint Gaussian CDF and density table. Linear interpolation at 1/512
# standard deviation spacing over the effective support of the PSF.
_grid = np.arange(-4096,4097)/512.
_table = np.column_stack([ndtr(_grid), np.exp(-.5*_grid**2)/np.sqrt(2*np.pi)])


@njit
def kernel(x):
    p = min(8191.999999,max(0.,4096.+512.*x))
    i = int(p)
    t = p-i
    return ((1-t)*_table[i,0]+t*_table[i+1,0],
            (1-t)*_table[i,1]+t*_table[i+1,1])


@njit
def fit_ray(values, r, edge, s, m, a, width):
    # Compare two constrained fits. One has a gap and uncertain shell
    # position. In contact the shell moves with the external contour.
    result = edge
    best = np.inf
    inv = 1./s
    for contact in (False,True):
        if contact and edge < m-2.5:
            continue
        skin = max(edge,m-.1) if contact else edge
        shift = gain = 0.
        for it in range(5):
            inner = skin+.1 if contact else m+shift
            gg, bb, hh = .002, 2.4, .37
            gs = 0.
            gr, br, hr = 0., -2.4*gain, -.37*shift
            cost = 0.
            for j in range(len(r)):
                x = (skin-r[j])*inv
                y = (inner-r[j])*inv
                z = y+width*inv
                tissue, gx = kernel(x)
                c1, gy = kernel(y)
                c2, gz = kernel(z)
                sheet = c2-c1
                res = values[j]-tissue-(a+gain)*sheet
                cost += res*res
                wall = (a+gain)*(gz-gy)*inv
                grad = gx*inv+(wall if contact else 0.)
                gg += grad*grad
                bb += sheet*sheet
                hh += wall*wall
                gs += grad*sheet
                gr += grad*res
                br += sheet*res
                hr += wall*res
            if it == 4:
                overlap = min(0.,skin-m+.12) if contact else max(0.,skin-inner)
                cost += .37*shift**2+2.4*gain**2+.36*overlap**2
                if cost < best:
                    result, best = skin, cost
                break
            if not contact:
                shift += hr/hh
            # Eliminate material fill from the local normal equations.
            step = (gr-gs*br/bb)/(gg-gs*gs/bb)
            gain += (br-gs*step)/bb
            skin += min(1.,max(-1.,step))
    return result


@njit
def fit_profiles(v, ok, sigma, mask, plastic, r, edge, width):
    out = np.zeros_like(edge)
    for t in range(len(v)):
        for i in range(v.shape[1]):
            for j in range(v.shape[2]):
                if ok[t,i,j]:
                    out[t,i,j] = fit_ray(v[t,i,j], r, edge[t,i,j], sigma[t],
                                         mask[i,j], plastic[i,j], width)
    return out


def deblend(c):
    v, ok, s, m, a, r, edge = prepare(c)
    return fit_profiles(v,ok,s.ravel(),m[0,:,:,0],a[0,:,:,0],r,edge,
                        float(c['thickness'])), ok


def regularize(c, raw, ok):
    base = smooth_fill(c,raw,ok,1.)
    # Thin-plate penalty on the change field. Free axial endpoints and
    # periodic angular coordinates. Borrow local motion from other fractions
    # through a trend plus smooth scan residual.
    t = c['fx'][:,None,None]
    y = base
    for outer in range(3):
        conf = ok/(1+((raw-y)/.63)**4)
        slope = (conf*t*y).sum(0)/(conf*t*t).sum(0).clip(.01)
        pred = t*slope
        pred += blur(conf*(y-pred),2.7)/blur(conf,2.7).clip(.01)
        for _ in range(24):
            d = np.roll(y,1,2)+np.roll(y,-1,2)-2*y
            grad = np.roll(d,1,2)+np.roll(d,-1,2)-2*d
            e = np.diff(y,n=2,axis=1)
            grad[:,:-2] += .8*e
            grad[:,1:-1] -= 1.6*e
            grad[:,2:] += .8*e
            y = y+.080*(conf*(raw-y)+.125*(pred-y)-.66*grad)
    return y


def recover(case):
    case = correct(case)
    edge, ok = deblend(case)
    rough = smooth_fill(case,edge,ok,.9)
    raw = register(case,np.where(ok,edge,rough))
    return case['plan'] + regularize(case,raw,ok)

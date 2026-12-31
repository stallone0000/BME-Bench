
def deblend(c):
    v, ok, s, m, a, r, edge = prepare(c)
    v,s,m,a,r,edge = (q.astype(np.float32) for q in (v,s,m,a,r,edge))
    # Two constrained fits. One has a gap and an uncertain nominal shell
    # position. In contact the shell moves with the external contour.
    best = np.inf
    result = edge.copy()
    for contact in [False,True]:
        skin = edge[...,None].copy()
        if contact:
            skin = np.maximum(skin,m-.1)
        shift = np.zeros_like(skin)
        gain = np.zeros_like(skin)
        for i in range(5):
            inner = skin+.1 if contact else m+shift
            x = (skin-r)/s
            y = (inner-r)/s
            z = y+float(c['thickness'])/s
            sheet = ndtr(z)-ndtr(y)
            tissue = ndtr(x)
            res = v-tissue-(a+gain)*sheet
            if i == 4:
                cost = (res**2).sum(-1)+(
                    .37*shift**2 + 2.4*gain**2 +
                    .36*(np.minimum(0,skin-m+.12)**2 if contact else
                         np.maximum(0,skin-inner)**2))[...,0]
                result = np.where(cost<best,skin[...,0],result)
                best = np.minimum(cost,best)
                break
            grad = .39894228/s*np.exp(-.5*x*x)
            wall = .39894228/s*(a+gain)*(np.exp(-.5*z*z)-np.exp(-.5*y*y))
            if contact:
                grad += wall
            else:
                shift += ((res*wall).sum(-1,keepdims=True)-.37*shift)/(
                    .37+(wall**2).sum(-1,keepdims=True))
            # Schur complement for skin location and uncertain material fill.
            g = (grad*sheet).sum(-1,keepdims=True)
            b = (sheet*sheet).sum(-1,keepdims=True)+2.4
            d = (res*sheet).sum(-1,keepdims=True)-2.4*gain
            step = ((grad*res).sum(-1,keepdims=True)-g*d/b)/(
                .002+(grad*grad).sum(-1,keepdims=True)-g*g/b)
            gain += (d-g*step)/b
            skin += np.clip(step,-1.,1.)
    return np.where(ok,result,0.),ok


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

import numpy as np
from scipy.ndimage import convolve1d
from geometry import setup

# family, N, views, bins, response, noise, radius factor, sampling pitch
plans = [
    ('wrap',48,40,79,.16,.006,2.6,.74),
    ('wide_pitch',56,36,69,.12,.005,3.8,1.01),
    ('dropout',48,32,81,.17,.006,2.8,.72),
    ('sparse',48,24,73,.13,.005,2,.79),
    ('stripe',64,36,99,.16,.006,3,.74),
    ('soft',56,34,91,.21,.005,2.7,.72),
    ('impulse',48,30,77,.15,.007,2.4,.76),
    ('sharp',64,38,95,.08,.006,3.2,.78),
    ('change',56,32,87,.17,.005,2.2,.74),
    ('large',72,40,109,.15,.005,3,.75),
    ('drift',48,32,83,.15,.006,1.8,.72),
    ('compound',56,30,85,.14,.005,4,.76)
]


def forward(rays, x, d, bins):
    p = np.array([r @ f.flatten() for r, f in zip(rays, x)]).reshape(2,-1,bins)
    w = d[...,None]/2
    out = .56*p
    out[...,1:] += (.22-w)*p[...,:-1]
    out[...,:-1] += (.22+w)*p[...,1:]
    return out


def adjoint(rays, g, d, n):
    p = np.pad(g, ((0,0),(0,0),(1,1)))
    w = d[...,None]/2
    q = (.22+w)*p[...,:-2] + .56*g + (.22-w)*p[...,2:]
    return np.stack([r.T @ f.flatten() for r,f in zip(rays,q)]).reshape(2,n,n)


def check_coverage(p, valid, hits, sigma, drift, encoder):
    ordinary = valid & ~hits
    unlocked = valid.any(axis=2)
    if not np.array_equal(drift[~unlocked], encoder[~unlocked]):
        raise ValueError("incorrect locked drift")
    if not np.all((sigma[ordinary] >= .0035) & (sigma[ordinary] <= .009)):
        raise ValueError("ordinary noise outside contract")
    if np.any(100 * ordinary.sum(axis=2)[unlocked] < 85 * valid.shape[2]):
        raise ValueError("insufficient view coverage")
    if np.any(100 * ordinary.sum(axis=1) < 80 * valid.shape[1]):
        raise ValueError("insufficient channel coverage")
    padded = np.pad(p, ((0, 0), (0, 0), (1, 1)))
    slope = (padded[..., 2:] - padded[..., :-2]) / 2
    weighted = np.divide(slope, sigma, out=np.zeros_like(slope), where=ordinary)
    if not np.all(np.linalg.norm(weighted, axis=2)[unlocked] >= 2000):
        raise ValueError("insufficient drift sensitivity")


def scan(i):
    family,n,v,b,h,noise,radius,pitch = plans[i]
    rng = np.random.default_rng(712381 + 997*i)
    shape = (2,v,b)
    phase = rng.uniform(-2,2) + (6 if family=='wrap' else 0)
    angle = phase + 2*np.pi/v*(np.arange(v)+np.array([[0],[.45]])+
                               rng.uniform(-.19,.19,(2,v)))
    valid = rng.random(shape) > .012
    if family in ('dropout','compound'):
        valid[i%2,7] = False
        valid[:,13:17,28:37] = False
    drift = .17*np.sin(3*angle)+rng.normal(0,.06,angle.shape)
    if family in ('drift','compound'):
        drift += .21*np.sign(np.cos(5*angle))
    drift = drift.clip(-.4,.4)
    encoder = (drift+rng.normal(0,.095,angle.shape)).clip(-.4,.4)
    drift[~valid.any(2)] = encoder[~valid.any(2)]
    stripe = rng.normal(0,.095,b)
    stripe[rng.choice(b,5,replace=False)] = np.array([1,-1,1,-1,1])*(
        1.32 if family in ('stripe','compound') else .41)
    data = setup(dict(n=n,angle=angle,radius=radius*n,pitch=pitch,spread=h,
                      valid=valid,encoder=encoder,y=np.zeros(shape)))
    y,x = (np.indices((n,n))-(n-1)/2)/n
    u = x*np.cos(phase)+y*np.sin(phase)
    w = y*np.cos(phase)-x*np.sin(phase)
    r = np.hypot((u-.016)/.36,(w+.02)/.414)
    body = (r<1)*(.96+.05*(i%2)) + .29*((r>.91)&(r<.97))
    body[np.hypot(u+.12,(w+.06)*.7)<.091] = .43
    body[np.hypot(u-.075,w-.19)<.078] = 1.54
    body[(abs(u-.16)<.045)&(abs(w+.085)<.105)] = .82
    # Vary the internal interfaces independently of the scanner rotation.
    anatomy = np.random.default_rng(8317+i)
    for _ in range(7):
        cx,cy = anatomy.uniform(-.21,.21,2)
        rx,ry = anatomy.uniform(.022,.062,2)
        body[np.hypot((u-cx)/rx,(w-cy)/ry)<1] += anatomy.uniform(-.14,.22)
    body += rng.normal(0,.00065,(n,n))*(r<1)
    pair = np.stack([body,body])
    for k in range(2):
        lesion = np.hypot(u-.075-.014*k,w+.016)<.043
        pair[k,lesion] += (.18 if family in ('change','compound') else .082)*(.6+.4*k)
    for axis in (1,2):
        pair = convolve1d(pair,[h,1-2*h,h],axis=axis,mode='reflect')
    pair *= data['mask']
    clean = forward(data['rays'],pair,drift,b)+stripe
    sigma = noise*(.74+.012*abs(clean))
    obs = clean + rng.normal(size=shape)*sigma
    hits = rng.random(shape)<(.005 if family in ('impulse','compound') else .0008)
    obs[hits] += rng.choice([-1,1],hits.sum())*rng.uniform(.35,1.2,hits.sum())
    ideal = np.stack([r @ f.ravel() for r, f in zip(data['rays'], pair)]).reshape(shape)
    check_coverage(ideal, valid, hits, sigma, drift, encoder)
    observed = np.where(valid,obs,0)
    data.update(y=observed,sigma=noise*(.74+.012*abs(observed)))
    return data,pair,drift,stripe,clean

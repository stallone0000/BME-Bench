import numpy as np
from scipy.ndimage import convolve1d
from geometry import setup

# family, N, views, bins, response, noise, radius factor, sampling pitch
plans = [
    ('wrap',48,40,79,.16,.005,2.6,.74), ('wrap',56,40,89,.18,.005,3.8,.75),
    ('dropout',48,38,81,.17,.005,2.8,.72), ('dropout',48,40,83,.15,.006,2,.73),
    ('stripe',48,39,81,.16,.006,3,.74), ('stripe',56,40,91,.19,.005,2.7,.72),
    ('impulse',48,40,77,.15,.005,2.4,.76), ('impulse',48,39,79,.18,.006,3.2,.74),
    ('change',48,40,81,.17,.005,2.2,.72), ('change',56,40,89,.19,.004,3,.73),
    ('drift',48,38,83,.15,.006,1.8,.72), ('drift',48,40,85,.18,.006,4,.71)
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


def scan(i):
    family,n,v,b,h,noise,radius,pitch = plans[i]
    rng = np.random.default_rng(712381 + 997*i)
    shape = (2,v,b)
    phase = rng.uniform(-2,2) + (6 if family=='wrap' else 0)
    angle = phase + 2*np.pi/v*(np.arange(v)+np.array([[0],[.45]])+
                               rng.uniform(-.19,.19,(2,v)))
    valid = rng.random(shape) > .012
    if family == 'dropout':
        valid[i%2,7] = False
        valid[:,13:17,28:37] = False
    drift = .17*np.sin(3*angle)+rng.normal(0,.06,angle.shape)
    if family == 'drift':
        drift += .21*np.sign(np.cos(5*angle))
    drift = drift.clip(-.4,.4)
    encoder = (drift+rng.normal(0,.095,angle.shape)).clip(-.4,.4)
    drift[~valid.any(2)] = encoder[~valid.any(2)]
    stripe = rng.normal(0,.095,b)
    stripe[rng.choice(b,5,replace=False)] = np.array([1,-1,1,-1,1])*(
        1.32 if family=='stripe' else .41)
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
    body += rng.normal(0,.00065,(n,n))*(r<1)
    pair = np.stack([body,body])
    for k in range(2):
        lesion = np.hypot(u-.075-.014*k,w+.016)<.043
        pair[k,lesion] += (.18 if family=='change' else .082)*(.6+.4*k)
    for axis in (1,2):
        pair = convolve1d(pair,[h,1-2*h,h],axis=axis,mode='reflect')
    pair *= data['mask']
    clean = forward(data['rays'],pair,drift,b)+stripe
    sigma = noise*(.74+.012*abs(clean))
    obs = clean + rng.normal(size=shape)*sigma
    hits = rng.random(shape)<(.005 if family=='impulse' else .0008)
    obs[hits] += rng.choice([-1,1],hits.sum())*rng.uniform(.35,1.2,hits.sum())
    data.update(y=np.where(valid,obs,0),sigma=sigma)
    return data,pair,drift,stripe,clean

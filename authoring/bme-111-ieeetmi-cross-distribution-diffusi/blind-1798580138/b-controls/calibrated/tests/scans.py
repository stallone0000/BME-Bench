import numpy as np
from scipy.ndimage import convolve1d
from geometry import setup

families = ('wrap', 'channel_excursions', 'view_loss', 'impulses', 'drift_reversal', 'focal_change')


def project(data, x):
    return np.array([a @ u.flatten() for a, u in zip(data['rays'], x)]).reshape(data['y'].shape)


def response(p, d, transpose=False):
    q = np.pad(p, ((0,0),(0,0),(1,1)))
    left, right = q[..., :-2], q[..., 2:]
    if transpose:
        left, right = right, left
    return .56*p + .22*(left+right) + .5*d[...,None]*(right-left)


def scan(i):
    rng = np.random.default_rng(310207 + i)
    f = i//2
    n = 56 if i in (3,10) else 48
    v = [38,40,40,39,40,40,40,39,40,38,40,40][i]
    b = 2*int(.74*n)+1
    pitch = .70 + .012*(i%4)
    phase = np.arange(v) + np.array([[0.],[.47]]) + rng.uniform(-.09,.09,(2,v))
    angle = 2*np.pi*phase/v + rng.uniform(.1,1) + (7 if f==0 else 0)
    shape = (2,v,b)
    data = setup(dict(n=n, angle=angle, radius=n*(1.5+2.5*(i%3)/2), pitch=pitch,
                      spread=max(.135,.09+.018*(i%6)), y=np.zeros(shape)))
    yy, xx = (np.indices((n,n))-(n-1)/2)*48/n
    phi = rng.uniform(-1,1)
    u = xx*np.cos(phi)+yy*np.sin(phi)-rng.uniform(-1,1)
    w = yy*np.cos(phi)-xx*np.sin(phi)-rng.uniform(-1,1)
    tissue = np.zeros_like(u)
    def ellipse(cx, cy, rx, ry):
        return ((u-cx)/rx)**2 + ((w-cy)/ry)**2 <= 1
    body = ellipse(0,0,18.5,16)
    tissue[body] = rng.uniform(.93,1.07)
    tissue[ellipse(-8,-2,6,10)] = .17
    tissue[ellipse(8,-3,6,9)] = .24
    tissue[ellipse(0,10,4,3)] = 1.86
    tissue[ellipse(0,10,1.6,1.2)] = .86
    tissue[ellipse(-1,-3,4,5)] = 1.12
    tissue[ellipse(11,6,2,1.6)] = 1.72
    tissue += body*rng.normal(0,.00055,tissue.shape)
    latent = np.stack([tissue,tissue])
    latent[1,ellipse(-7,-4,1.6,2)] += .48 if f==5 else .12
    latent[1,ellipse(2,4,2,1)] -= .08
    if f==5:
        latent[1,ellipse(7,-1,1,1.5)] += .63
    h = data['spread']
    for axis in (1,2):
        latent = convolve1d(latent,[h,1-2*h,h],axis=axis)
    x = latent*data['mask']
    p = project(data,x)
    d = .23*np.sin(3*angle) + rng.normal(0,.052,angle.shape)
    if f==4:
        d = .36*(-1.)**np.arange(v)+rng.normal(0,.04,angle.shape)
    d = d.clip(-.4,.4)
    c = rng.normal(0,.055,b)
    c[rng.choice(b,5,replace=False)] = np.linspace(-1.5,1.5,5) * (1 if f==1 else .49)
    clean = response(p,d)+c
    s = .0035 + (.0014 if f==3 else .00075)*np.clip(clean/n,0,1)
    y = clean + rng.normal(size=shape)*s
    valid = np.ones(shape,bool)
    impulses = np.zeros(shape,bool)
    for k in range(2):
        for j in range(v):
            indices = rng.choice(b,4,replace=False)
            valid[k,j,indices[0]] = False
            if f==3 or j%4==1:
                impulses[k,j,indices[1:3 if f==3 else 2]] = True
        if f==2:
            valid[k,3+k] = False
            valid[k,10:12,20:25] = False
    y[impulses] += rng.choice([-1,1], impulses.sum())*rng.uniform(.3,2,impulses.sum())
    encoder = (d+rng.normal(0,.095,d.shape)).clip(-.4,.4)
    locked = ~valid.any(-1)
    encoder[locked] = d[locked]
    ordinary = valid & ~impulses
    q = np.pad(p,((0,0),(0,0),(1,1)))
    strength = np.linalg.norm((q[...,2:]-q[...,:-2])*.5/s*ordinary,axis=2)
    assert np.all(strength[~locked]>=2000), strength.min()
    assert np.all(ordinary.mean(2)[~locked]>=.85)
    assert np.all(ordinary.mean(1)>=.8), ordinary.mean(1).min()
    data.update(y=y*valid, valid=valid, encoder=encoder,
                sigma=.0035+(.0014 if f==3 else .00075)*np.clip(y*valid/n,0,1))
    return data,x,d,c,clean

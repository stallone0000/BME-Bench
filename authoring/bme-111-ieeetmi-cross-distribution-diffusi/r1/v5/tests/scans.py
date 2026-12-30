"""Independent acquisition simulator. States are stored in exposure order."""
import numpy as np
from scipy.ndimage import convolve1d
from geometry import setup

SEED = 792511
families = ('spectrum_switch', 'long_tail', 'view_dropout', 'drift_reversal')
repeats = 3


def project(data, x):
    return np.array([a @ u.flatten() for a,u in zip(data['rays'], x)]).reshape(data['y'].shape)


def response(p, d, transpose=False):
    q = np.pad(p, ((0,0),(0,0),(1,1)))
    left, right = q[..., :-2], q[..., 2:]
    if transpose:
        left, right = right, left
    return .56*p + .22*(left+right) + .5*d[...,None]*(right-left)


def acquire(data, x, d, c, initial):
    length = response(project(data,x),d)
    a = data['soft'][...,None]
    exposure = data['fluence'][...,None]
    photons = exposure*(a*np.exp(-.036*length)+(1-a)*np.exp(-.018*length))
    state = initial.copy()
    stored = np.empty_like(length)
    r = data['retention'][:,None]
    w = data['fraction']
    for j in range(length.shape[1]):
        for k in range(2):
            p = photons[k,j]
            stored[k,j] = (1-w.sum())*p + w @ state
            state = r*state+(1-r)*p
    return -np.log(stored/exposure)/.026 + c/exposure, state


def anatomy(rng, n):
    yy,xx = (np.indices((n,n))-(n-1)/2)*48/n
    phi = rng.uniform(-1.5,1.5)
    u = xx*np.cos(phi)+yy*np.sin(phi)-rng.uniform(-1,1)
    v = yy*np.cos(phi)-xx*np.sin(phi)-rng.uniform(-1,1)
    def ellipse(cx,cy,rx,ry):
        return ((u-cx)/rx)**2 + ((v-cy)/ry)**2 <= 1
    body = ellipse(0,0,rng.uniform(18,19),rng.uniform(15,16))
    tissue = body*rng.uniform(.94,1.06)
    tissue[ellipse(-8,-2,6,10)] = rng.uniform(.15,.24)
    tissue[ellipse(8,-3,6,9)] = rng.uniform(.18,.26)
    tissue[ellipse(0,10,4,3)] = rng.uniform(1.65,1.9)
    tissue[ellipse(0,10,1.6,1.2)] = .86
    tissue[ellipse(-1,-3,4,5)] = 1.12
    tissue[ellipse(11,6,2,1.6)] = 1.72
    tissue += body*rng.normal(0,.0016,tissue.shape)
    # Small inclusions and internal low contrast boundaries.
    for j in range(4):
        cx,cy = rng.uniform(-11,11),rng.uniform(-8,8)
        m = ellipse(cx,cy,rng.uniform(1,2.5),rng.uniform(1,2.5))
        tissue[m & body] += rng.uniform(-.09,.16)
    pair = np.stack([tissue,tissue])
    pair[1,ellipse(-7,-4,1.6,2)] += rng.uniform(.14,.44)
    pair[1,ellipse(2,4,2,1)] -= .08
    enhanced = pair.copy()
    for k in range(2):
        enhanced[k,ellipse(-1+k*.35,-3,2.5,3.5)] += rng.uniform(.16,.32)
        enhanced[k,ellipse(7,-1,1.5,2)] += rng.uniform(.11,.29)
        enhanced[k,ellipse(-8,2,2,1.5)] -= rng.uniform(.025,.045)
    cx,cy = rng.uniform(-10,10),rng.uniform(-6,6)
    enhanced[1,ellipse(cx,cy,1.3,1.7)] += rng.uniform(.1,.23)
    return pair.clip(0,2.5), enhanced.clip(0,2.5)


def exam(i):
    # Fixed phantom fixtures and scan protocols, independent acquisition draws.
    rng = np.random.default_rng([792511,i])
    acquisition = np.random.default_rng([SEED,i,1])
    family = i//repeats
    n = (48,48,56)[i%repeats]
    b = 2*int(.76*n)+1
    c = acquisition.normal(0,.065,b)
    c[acquisition.choice(b,5,replace=False)] = np.linspace(-1.35,1.35,5)
    start = np.ones((2,b))
    angle0 = rng.uniform(-4,7)
    h = rng.uniform(.14,.18)
    baseline,enhanced = anatomy(rng,n)
    # Repeat an examination with new tissue texture, contrast uptake and scanner errors.
    delta = (enhanced-baseline)*acquisition.uniform(.80,1.20,(2,1,1))
    baseline = np.where(baseline>0, baseline+acquisition.normal(0,.0008,baseline.shape), 0.)
    for epoch,latent in enumerate((baseline,baseline+delta)):
        v = 40 if not epoch else (20,22,24)[i%repeats]
        shape = (2,v,b)
        phase = np.arange(v)+np.array([[0.],[.47]])+rng.uniform(-.09,.09,(2,v))
        angle = 2*np.pi*phase/v + angle0 + epoch*.12
        pulse = np.arange(2*v).reshape(v,2).T
        soft = .5+(.32 if family==0 else .18)*(-1.)**(pulse//3+epoch)
        fluence = 1+(.34 if family==0 else .31)*np.sin(.8*pulse+.65*epoch)
        data = setup(dict(n=n,angle=angle,radius=n*rng.uniform(1.8,3.4),
                     pitch=rng.uniform(.70,.74),spread=h,y=np.zeros(shape),
                     soft=soft,fluence=fluence,epoch=epoch,
                     retention=np.array([.39,.93] if family==1 else [.28,.83]),
                     fraction=np.array([.13,.09] if family==1 else [.10,.055])))
        x = latent.clip(0,2.5)
        for axis in (1,2):
            x = convolve1d(x,[h,1-2*h,h],axis=axis)
        x = x*data['mask']
        d = .23*np.sin(3*angle)+acquisition.normal(0,.055,angle.shape)
        if family==3:
            d = .36*(-1.)**np.arange(v)+acquisition.normal(0,.04,angle.shape)
        d = d.clip(-.4,.4)
        clean,end = acquire(data,x,d,c,start)
        def noise(q):
            return .0038+.0016*np.clip(q/n,0,1)
        y = clean+acquisition.normal(size=shape)*noise(clean)
        valid = np.ones(shape,bool)
        impulses = np.zeros(shape,bool)
        for k in range(2):
            for j in range(v):
                miss,spike = rng.choice(b,2,replace=False)
                valid[k,j,miss] = False
                if j%2==0 or family==0:
                    impulses[k,j,spike] = True
            if family==2:
                valid[k,3+k] = False
                valid[k,10:12,20:25] = False
        y[impulses] += acquisition.choice([-1,1],impulses.sum())*acquisition.uniform(.25,1.8,impulses.sum())
        encoder = (d+acquisition.normal(0,.095,d.shape)).clip(-.4,.4)
        locked = ~valid.any(-1)
        encoder[locked] = d[locked]
        ordinary = valid & ~impulses
        assert np.all(ordinary.mean(2)[~locked]>=.85)
        assert np.all(ordinary.mean(1)>=.65)
        # Same-pulse sensitivity, conservatively ignoring all later pulses.
        p = project(data,x)
        pad = np.pad(p,((0,0),(0,0),(1,1)))
        slope = (pad[...,2:]-pad[...,:-2])*.5
        l = response(p,d)
        a,I = soft[...,None],fluence[...,None]
        flux = I*np.exp(-.026*(clean-c/I))
        deriv = I*(.036*a*np.exp(-.036*l)+.018*(1-a)*np.exp(-.018*l))
        derivative = (1-data['fraction'].sum())*deriv*slope/(.026*flux)
        strength = np.linalg.norm(ordinary*derivative/noise(clean),axis=-1)
        assert np.min(strength[~locked])>=700
        data.update(y=y*valid,valid=valid,encoder=encoder,sigma=noise(y*valid))
        yield data,x,d,c,clean
        start = end

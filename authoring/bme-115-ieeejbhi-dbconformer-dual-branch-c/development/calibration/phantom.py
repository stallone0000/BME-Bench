"""Motor-strip scalp array and acquisition bench. All voltages in microvolts."""
import numpy as np

T = 1024
t = np.arange(T) / 256
f = np.fft.rfftfreq(T, 1 / 256)
xy = np.array([(x, y) for y in (1, 0, -1) for x in range(-3, 4)
               if (x, y) != (0, 1)])
centres = np.array([[-2,0],[2,0],[0,0],[-1.4,1.1],[1.4,1.1],
                    [-2.3,-1.2],[2.3,-1.2],[0,-1.3]])
# name, gain drift, nuisance, pilot rms, noise, loss, bursts, gap, geometry, background
families = [
    ('sweat', .23, .6, 5, .69, .12, 7, 70, .19, .93),
    ('chewing', .12, 1.6, 6, .73, .10, 8, 51, .14, 1.0),
    ('radio', .14, .8, 8, .70, .27, 6, 100, .16, 1.1),
    ('contact', .10, .7, 6, .67, .11, 18, 95, .17, .85),
    ('weak beacon', .17, .9, 3.8, .63, .12, 8, 50, .17, 1.1),
    ('displaced cap', .14, 1., 6, .76, .14, 10, 73, .32, .96),
    ('blink train', .15, 1.65, 5, .72, .12, 9, 93, .16, .97),
    ('low rhythm', .17, .7, 6, .70, .11, 11, 80, .13, .74),
    ('impedance', .21, 1., 7, .89, .09, 9, 54, .18, 1.05),
    ('cable swing', .16, 1.4, 6, .73, .16, 11, 76, .16, .97),
    ('lateral loss', .18, .8, 6, .66, .13, 10, 162, .21, .96),
    ('fatigue', .18, 1., 5, .66, .12, 12, 68, .15, .90),
]


def geometry(rng, shift):
    src = centres + rng.normal(0, shift, centres.shape)
    d = np.sum((xy[:,None]-src)**2, axis=-1)
    # Softened radial sources and a symmetric orthogonal mode calibration.
    a = (d + rng.uniform(.72, 1.38, 8)**2)**(-1.5)
    u, _, v = np.linalg.svd(a, full_matrices=False)
    return u @ v


def noise(rng, shape, spectrum):
    v = np.fft.irfft(np.fft.rfft(rng.standard_normal(shape)) * spectrum)
    return v / v.std(axis=-1, keepdims=True)


def brain(rng, label, strength=1., fatigue=0.):
    peak = rng.uniform(9.2, 12.4) - fatigue
    mu = noise(rng, (8,T), np.exp(-.5*((f-peak)/1.25)**2))
    beta = noise(rng, (8,T), np.exp(-.5*((f-rng.uniform(18,25))/3.1)**2))
    bg = noise(rng, (8,T), ((f>=4)&(f<=40)) / (f+1)**.92)
    active = np.exp(-((t-rng.uniform(1.85,2.25))/rng.uniform(1.,1.45))**6)
    rebound = np.exp(-((t-rng.uniform(3.45,3.8))/.24)**2)
    suppression = np.array([.17, .78, .39, .32, .24, .05, .05, .1])
    if label:
        suppression = suppression[[1,0,2,4,3,6,5,7]]
    m = suppression[:,None]
    s = (9*mu*(1-m*active) + 6*beta*(1-.82*m*active+1.6*m*rebound) + 4*bg)
    s *= rng.uniform(.8, 1.23, (8,1)) * strength
    return np.fft.irfft(np.fft.rfft(s)*((f>=4)&(f<=40)))


def witnesses(rng, name):
    blink = noise(rng, T, np.exp(-.5*((f-6)/3)**2))*6
    for p in rng.uniform(.15,3.9, 7 if name=='blink train' else 3):
        blink += rng.uniform(60,130)*np.exp(-((t-p)/rng.uniform(.05,.15))**2)
    env = np.full(T, .18)
    for p in rng.uniform(0,4, 6 if name=='chewing' else 3):
        env += np.exp(-((t-p)/.21)**2)
    muscle = 33*env*noise(rng,T, np.exp(-.5*((f-36)/19)**2))
    if name=='cable swing':
        muscle += 27*np.sin(2*np.pi*(6*t+.52*t*t))
    return np.array([blink, muscle])


def session(index, count=6):
    rng = np.random.default_rng(581402 + index*1337)
    name, drift, amp, beacon, level, loss, pops, gap, shift, strength = families[index]
    L = geometry(rng, shift)
    sigma = level*rng.uniform(.71, 1.39, (20,1))
    mean = rng.normal(0,.095,(20,3,1))
    mean[:,0] += 1
    mean[:,1,0] += .23 + .15*xy[:,1]
    mean[:,2,0] += .07*xy[:,0]
    K = 9
    basis = np.array([np.interp(t, np.linspace(0,4,K), row) for row in np.eye(K)])
    for i in range(count):
        label = int(rng.integers(2))
        x = L @ brain(rng, label, strength, i*.31 if name=='fatigue' else 0)
        W = witnesses(rng, name)
        p = np.sqrt(2)*beacon*np.cos(2*np.pi*rng.uniform(82,102)*t+rng.uniform(0,6.28))
        knots = mean + rng.normal(size=(20,3,K))*np.array([drift,.095,.135])[None,:,None]
        knots[:,0] = knots[:,0].clip(.54,1.52)
        knots[:,1:] *= amp
        g, a, b = (knots @ basis).transpose(1,0,2)
        y = g*(x+p) + a*W[0] + b*W[1] + rng.normal(size=x.shape)*sigma
        # Asynchronous packet loss plus prolonged grouped electrode outages.
        valid = np.repeat(rng.random((20,T//8)) > loss,8,axis=1)
        for j in range(5):
            leads = rng.choice(20, 4, replace=False)
            if name=='lateral loss':
                leads = [0,1,7,13,14] if i%2 else [4,5,11,18,19]
            start = rng.integers(0,T-gap)
            valid[leads, start:start+gap] = False
        for _ in range(pops):
            ch = rng.integers(20)
            n = rng.integers(15,106)
            k = rng.integers(0,T-n)
            if rng.random() < .5:
                burst = rng.normal(0,rng.uniform(9,36),n)
            else:
                burst = rng.choice([-1,1])*rng.uniform(35,130)*np.exp(-np.arange(n)/rng.uniform(7,55))
            y[ch,k:k+n] += burst
        valid &= abs(y)<175
        packet = dict(y=np.where(valid,y,0.), valid=valid, modes=L, pilot=p, aux=W,
                      basis=basis, sigma=sigma)
        yield packet, x, g, label

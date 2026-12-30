import numpy as np

# Nominal bpm, trend, density noise, exposure spread, invalid probability, specular strength
REGIMES = {
    'steady-light': (78, 1, .016, .27, .03, 0),
    'slow-rise': (61, 4, .015, .38, .07, 6),
    'fast-fall': (155, -5, .021, .41, .08, 8),
    'sprint': (167, 2, .017, .36, .11, 5),
    'deceleration': (108, -5.9, .023, .47, .09, 7),
    'acceleration': (87, 5.9, .021, .51, .12, 10),
    'shutter-drift': (119, -2, .019, .68, .06, 4),
    'glare': (103, 3, .024, .44, .10, 24),
    'low-light': (126, -3, .039, .32, .14, 8),
    'nir-loss': (96, 4, .023, .42, .12, 12),
    'rgb-loss': (113, -4, .014, .33, .04, 5),
    'bed-gap': (88, 2, .017, .39, .09, 7),
    'sync-gap': (121, 1, .016, .34, .06, 5),
    'chromatic-drift': (100, -3, .021, .43, .13, 10),
    'edge-loss': (116, 2, .016, .36, .08, 8),
    'mixed': (137, -4, .026, .49, .17, 16),
}


def clip(name, rep):
    bpm, slope, noise, width, loss, gloss = REGIMES[name]
    rng = np.random.default_rng([948712, list(REGIMES).index(name), rep])
    u = rng.uniform
    n = np.arange(160)
    t = n/30
    tau = rng.permutation([-1., -.36, .36, 1.])*u(.031, .044)
    s = t[:, None] - tau
    bpm += u(-3, 3)
    phase = u(-np.pi, np.pi) + np.pi/30*(bpm*s + .5*slope*s*s)
    rate = bpm + slope*t
    for freq, mag in [(u(.13,.22),u(4,6.8)), (u(.31,.446),u(3,6.6))]:
        w, a = 2*np.pi*freq, u(0, 2*np.pi)
        rate += mag*np.sin(w*t+a)
        phase -= np.pi/30*mag*np.cos(w*s+a)/w
    amplitude = u(.82,1.18,4)*(1 + .095*np.sin(2*np.pi*u(.18,.29)*t[:,None]+u(0,6))
                              + .034*np.cos(2*np.pi*u(.09,.17)*t[:,None]+u(0,6,4)))
    q = amplitude*(np.sin(phase) + u(.14,.29,4)*np.sin(2*phase+u(-2,2,4))
                  + u(.045,.115,4)*np.sin(3*phase+u(-2,2,4)))
    y,x = np.indices((16,16))
    zone = (x >= 7+rep).astype(int)+2*(y >= 9-rep)
    flat = u(.34,.75,(16,16,4))
    sens = u(.65,1.35,flat.shape)*[2.6,5.4,2.,3.2]
    modes = np.zeros((16,16,4,7))
    modes[:,:,:3,:3] = np.eye(3)
    modes[:,:,:3,3] = (x[...,None]-7.5)/8
    modes[:,:,:3,4] = (y[...,None]-7.5)/8*np.array([1.,.7,.4])
    modes[:,:,3,5] = 1
    modes[:,:,3,6] = (x-y)/15
    shutters = []
    for b in range(2):
        drift = (.39 if name=='shutter-drift' else .23)*np.sin(t*u(.8,2)+u(0,6))
        sd = width*(1+.16*np.cos(1.7*t+b))
        h = np.exp(-.5*((n[None,:]-n[:,None]-drift[:,None])/sd[:,None])**2)
        shutters.append(h/h.sum(1,keepdims=True))
    illumination = (30 if name=='chromatic-drift' else 9)*(
        np.sin(t[:,None]*u(5,16,7)+u(0,6,7))+rng.normal(0,.4,(160,7)))
    density = (illumination@modes.reshape(-1,7).T).reshape(160,16,16,4)
    for b, channels in enumerate([slice(3),slice(3,4)]):
        density[...,channels] += (shutters[b]@q)[:,zone,None]*sens[...,channels]
    sigma = noise*u(.65,1.5,density.shape)*(1+.32*np.sin(2*t[:,None,None,None]+x[...,None]/6))
    density += sigma*rng.standard_normal(density.shape)
    spot = (x-7-6*np.sin(t[:,None,None]*2))**2+(y-7-5*np.cos(t[:,None,None]*3))**2 < 6
    density[spot] -= gloss*u(.5,1.6,4)
    spikes = rng.random(density.shape)<.009
    density[spikes] += rng.normal(0,17,spikes.sum())
    missing = rng.random(density.shape)<loss
    if name=='nir-loss': missing[24:123,:,:,3] = True
    if name=='rgb-loss': missing[50:81,:,:,:3] = True
    if name in ('bed-gap','mixed'): missing[63:67,zone==rep] = True
    if name=='sync-gap': missing[77:79] = True
    if name=='edge-loss': missing[[0,-1],:,:,1:] = True
    video = flat*np.exp(-density/1000)
    video[missing] = sigma[missing] = 0
    assert np.all((video>=0)&(video<1)) and 40<=rate.min()<=rate.max()<=200
    return dict(video=video,flat=flat,zone=zone,sensitivity=sens,sigma=sigma,
                modes=modes,shutter=np.stack(shutters)), q, rate[20:140]

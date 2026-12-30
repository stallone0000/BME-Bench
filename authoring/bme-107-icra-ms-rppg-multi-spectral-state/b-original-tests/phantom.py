"""Paired log-attenuation scans from a four-bed optical flow phantom."""
import numpy as np
from scipy.ndimage import gaussian_filter

# Central rate, excursion, optical contrast, read floor, glint coverage,
# shutter width, angular shading amplitude, sensor impairment, transient speed.
PROFILES = [
    (61,  7, .90, 1.0, .05, .35, 30, 0, .24),
    (77, 13, .65, 1.3, .10, .45, 70, 1, .35),
    (93, 15, .95, 1.2, .08, .65, 55, 2, .44),
    (112,19, .83, 1.1, .13, .53, 80, 3, .32),
    (135,13, 1.0, 1.0, .09, .50, 45, 4, .29),
    (70, 12, .80, 1.2, .15, .44, 95, 5, .37),
    (90, 16, .70, 1.3, .07, .69, 60, 6, .28),
    (101,21, .90, 1.1, .12, .55, 70, 7, .41),
    (121,17, .85, 1.2, .10, .61, 80, 8, .36),
    (84, 15, .64, 1.0, .11, .48, 75, 9, .39),
    (105,17, .82, 1.2, .12, .59, 85,10, .25),
    (67,  8, .68, 1.3, .09, .57, 65,11, .32),
]


def record(i, j):
    bpm, dev, gain, noise, glint, width, shade, fault, speed = PROFILES[i]
    rng = np.random.default_rng([803167, j, i, 47132])
    U, N = rng.uniform, rng.standard_normal
    n = np.arange(160)
    t = n / 30.
    tau = 2*np.pi
    # Central phase in radians. The driver combines slow rate changes with
    # respiratory modulation and localized acceleration.
    base = bpm + U(-3,3)
    center = U(1.5,3.9)
    sign = (-1)**j
    cycles = [(.55, speed, U(0,tau)), (.30, U(.11,.19), U(0,tau))]
    ramp = U(.26,.52)
    def source(x):
        z = (x-center)/ramp
        frequency = base + sign*.54*dev*np.tanh(z)
        integ = base*x + sign*.54*dev*ramp*np.log(np.cosh(z))
        for mag, f, a in cycles:
            frequency += dev*mag*np.sin(tau*f*x+a)
            integ -= dev*mag*np.cos(tau*f*x+a)/(tau*f)
        return frequency, integ*tau/60

    f, _ = source(t)
    shifts = U(0, .065, 4)
    shifts -= shifts.mean()
    _, phase = source(t[:,None]-shifts)
    phase += U(0,tau)
    envelope = 1 + U(.07,.21)*np.sin(tau*U(.16,.37)*t[:,None]+U(0,tau))
    envelope = envelope * U(.72,1.24,4) * (1+.055*np.sin(t[:,None]*1.25+U(0,tau,4)))
    h2, h3 = U(.13,.31,4), U(.035,.115,4)
    pulse = envelope*(np.sin(phase) + h2*np.sin(2*phase+U(-.7,.5,4))
                      + h3*np.sin(3*phase+U(-1.1,.6,4)))
    # Per-tile flat field, log-extinction and illumination modes.
    y,x = np.mgrid[-1:1:16j,-1:1:16j]
    zone = (x>0).astype(int) + 2*(y>0)
    def texture(s):
        g = gaussian_filter(N(x.shape),s)
        return g/g.std() - g.mean()/g.std()
    flat = np.clip(U(.28,.68,4)*(1+.13*texture(1.7)[...,None]), .16,.77)
    sens = gain*np.array([1.55,4.2,1.95,1.65])*U(.85,1.15,4)
    sens = sens * np.exp(.23*texture(.85)[...,None]+.055*N(flat.shape))
    modes = np.zeros((16,16,4,10))
    modes[...,:3,:3] = np.eye(3)
    for k,pattern in enumerate([x,y,texture(1.8)],3):
        modes[...,:3,k] = pattern[...,None]*U(.63,1.25,3)
    modes[...,3,6:] = np.stack([np.ones_like(x),x,y,texture(1.6)],-1)
    # Sensor-specific exposure centers, asynchronous sampling and motion blur.
    shutters = []
    for b in range(2):
        pos = n + U(-.9,.9) + .39*np.sin(t*2+U(0,tau)) + .08*N(160)
        spread = width*(1+.26*np.sin(3*t+U(0,tau)))
        q = (n[None,:]-pos[:,None]) / spread[:,None]
        w = np.exp(-.5*q*q)
        w[abs(n[None,:]-pos[:,None])>4] = 0
        shutters.append(w/w.sum(1,keepdims=True))
    shutter = np.stack(shutters)
    observed = np.stack([s@pulse for s in shutter])
    signal = np.concatenate(
        [np.repeat(observed[0][:,zone,None],3,axis=-1),observed[1][:,zone,None]],-1)
    drive = np.array([np.sin(tau*U(.17,2.6)*t+U(0,tau)) for _ in range(10)]).T
    drive += gaussian_filter(N((160,10)),(1.5,0))
    drive += np.tanh((t[:,None]-U(.8,4.8,10))*10)*U(-1.5,1.5,10)
    drive *= shade*np.array([1,1,1,.41,.41,.32,.52,.23,.23,.19])
    od = signal*sens + np.einsum('tk,hwck->thwc',drive,modes)
    shape = od.shape
    log_sd = noise*np.array([1.9,2.,2.2,1.25])*np.sqrt(.5/flat) * np.ones(shape)
    # Spatially moving glints and line-of-sight losses.
    for b,channels in enumerate([slice(0,3),slice(3,4)]):
        dx = x - .79*np.sin(t[:,None,None]*U(2.,5.)+U(0,tau))
        dy = y - .72*np.sin(t[:,None,None]*U(.9,3.)+U(0,tau))
        blob = np.exp(-(dx**2+dy**2)/(glint*.39))
        od[...,channels] -= U(15,68)*blob[...,None]*U(.7,1.3,4)[channels]
        bad = rng.random(blob.shape)<.018
        od[...,channels] += (bad*N(blob.shape)*30)[...,None]
    loss = rng.random(shape)<.055
    def impair(start,end,channels,level,region=True):
        window = ((n>=start)&(n<end))[:,None,None] & region
        if level==0:
            loss[...,channels] |= window[...,None]
        else:
            log_sd[...,channels] *= np.where(window,level,1.)[...,None]
    rgb, ir = slice(0,3), slice(3,4)
    if fault==1: impair(33,99,rgb,7)
    if fault==2: impair(66,102,ir,0)
    if fault==3: impair(38,94,rgb,0,x<0)
    if fault==4: impair(80,120,rgb,0)
    if fault==5: impair(34,75,ir,5); impair(76,109,rgb,5)
    if fault==6: impair(48,118,slice(1,2),0)
    if fault==7: impair(27,53,rgb,0); impair(110,142,ir,0)
    if fault==8: impair(54,90,ir,0,y>0); impair(44,84,rgb,7,x>0)
    if fault==9: impair(62,69,slice(None),0); impair(84,130,rgb,3)
    if fault==10: impair(23,124,rgb,0,zone==j); impair(56,64,ir,0)
    if fault==11: impair(31,76,rgb,0); impair(89,130,ir,0)
    video = flat*np.exp(-(od + log_sd*N(shape))/1000)
    loss |= video>=1
    video[loss] = log_sd[loss] = 0.
    sample = dict(flat=flat, video=video, sigma=log_sd, zone=zone, modes=modes,
                  shutter=shutter, sensitivity=sens)
    return sample,pulse,f[20:140]

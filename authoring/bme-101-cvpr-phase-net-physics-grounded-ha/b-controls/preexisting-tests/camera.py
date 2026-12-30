"""Registered facial photometry. All frequencies in Hz unless stated."""
import numpy as np

FS = 30
N = 840
# rate, excursion, modulation, read noise, motion amplitude, moving area,
# color cast, maximum shutter loss, waveform asymmetry, lens flare
CASES = [
    (67,  9, .11, .32, 1.35, .34, .10, 17, .22, .7),
    (92, 17, .09, .38, 2.15, .39, .14, 14, .27, .4),
    (78, 10, .17, .55, 1.25, .32, .16, 16, .17, .6),
    (119,14, .13, .36, 1.85, .40, .11, 20, .24, .8),
    (63, 11, .10, .43, 1.65, .42, .09, 21, .32, .4),
    (94, 19, .12, .29, 2.35, .42, .14, 15, .19, .9),
    (81, 14, .10, .36, 1.50, .38, .22, 22, .25, .7),
    (107,16, .15, .40, 1.80, .37, .11, 16, .28, .6),
    (71,  7, .18, .45, 2.30, .35, .15, 19, .24, .6),
    (102,10, .10, .49, 1.85, .41, .17, 23, .21, .5),
    (87, 18, .11, .33, 2.10, .44, .12, 18, .31, .7),
    (115,19, .10, .47, 1.30, .32, .15, 19, .22, .9),
]
TAU = 2*np.pi

def cardiac(rng, base, swing, mod, shape):
    t = np.arange(-150, N)/FS
    def sine(f):
        return np.sin(TAU*f*t + rng.uniform(0, TAU))
    rate = base + swing*(.77*sine(mod) + .23*sine(.27)) + 2*sine(.041)
    phase = np.cumsum(TAU*rate/60/FS) + rng.uniform(0, TAU)
    waveform = np.zeros_like(t)
    # Three compliant modes driven at cardiac harmonics, with respiratory
    # envelope and variable reflected-wave phase. Normalize the drive at
    # the local carrier using the discrete complex dynamic stiffness.
    for h, level, offset in [(1, 1., 0), (2, shape, -.75), (3, .075, -1.4)]:
        omega = TAU*rate/60*h
        alpha = 1.3*omega
        k = (omega*1.18)**2
        q = np.exp(-1j*omega/FS)
        stiffness = FS**2*(1-q)**2 + alpha*FS*(1-q) + k*q
        amp = level*(1 + .13*sine(.232) + .075*sine(.065))
        angle = h*phase + offset + (h-1)*(.35*sine(.077) + rng.uniform(-.6,.6))
        drive = amp*np.real(np.exp(1j*angle)*stiffness)
        z = v = 0.
        for i in range(t.size):
            v = (v+(drive[i]-k[i]*z)/FS)/(1+alpha[i]/FS)
            z += v/FS
            waveform[i] += z
    return waveform[-N:], np.convolve(rate, np.ones(30)/30, 'valid')[-N:]

def film(case, replica):
    rng = np.random.default_rng([4839001, case, replica])
    base,swing,mod,read,motion,area,cast,loss,shape,flare = CASES[case]
    pulse,bpm = cardiac(rng, base+rng.uniform(-2,2), swing, mod, shape)
    t = np.arange(N)[:,None,None]/FS
    h,w = np.mgrid[-1:1:8j,-1:1:8j]
    def osc(f):
        return np.sin(TAU*f*t + rng.uniform(0, TAU))
    # Smooth moving patches of local skin deformation and specular reflection.
    def patch(freq, size):
        d = (h-.79*osc(freq))**2 + (w-.76*osc(freq*1.36))**2
        return 1/(1+np.exp(13*(d-size)))
    field = patch(.133+case*.005, area*1.7)
    other = patch(.28+case*.004, area*.74)
    lighting = .0015*osc(.31) + .001*osc(1.37)
    color = .00056*osc(.41) + .00035*osc(1.63)
    gait = np.sin(TAU*(base/60+rng.uniform(-.26,.26))*t + 1.3*osc(.15))
    movement = motion*field*(gait + .45*osc(.48))
    glint = flare*other*(.6+osc(1.77)+.5*osc(.63))
    # Impulses and temporally coherent field errors.
    for i in rng.integers(0,N-9,14):
        glint[i:i+8] += rng.uniform(-3,3)*patch(.54,.49)[i:i+8]
    # Different spatial structure, timing, or spectral confound in each family.
    if case == 0:  # breathing, slow vertical drift
        movement += .72*osc(.27)*(h+.18)
    elif case == 1:  # abrupt yaw reversals
        movement += 1.1*w*np.tanh(6*osc(.36))
    elif case == 2:  # dimming across half the sensor
        glint += .62*other*osc(.74)*np.sign(w)
    elif case == 3:  # spatially varying rolling exposure
        glint += .68*np.sin(13*t + 2*h)*field
    elif case == 4:  # speaking
        movement += 1.4*(h>.35)*osc(2.5)*(.5+.5*osc(.38))
    elif case == 5:  # exercise, cadence crossing
        movement += 1.1*other*np.sin(TAU*(1.25*t+.012*t*t))
    elif case == 6:  # screen color jumps
        glint += .87*other*np.sign(osc(.58))
    elif case == 7:  # tremor
        movement += .66*field*osc(5.3)
    elif case == 8:  # moving reflection
        glint += 1.56*np.exp(-30*(w-.91*osc(.42))**2)
    elif case == 9:  # blink clusters
        movement += 1.87*(abs(h+.4)<.23)*(osc(.51)>.7)*osc(3.8)
    elif case == 10:  # slowly shifting spatial boundary
        glint += .93*(w>osc(.074))*h*osc(1.37)
    else:  # intermittent high-frequency vibration
        movement += .88*(osc(.25)>0)*w*osc(6.2)
    # A changing broad oblique light alters diffuse and specular paths.
    movement += .62 * np.maximum(0., .68+osc(.19)) * (1+w*osc(.21)) * osc(.91+.101*case)
    glint += .57 * np.maximum(0., .69+osc(.23)) * (1+h*osc(.17)) * osc(1.98-.086*case)
    shadow = lighting + .054*movement + .046*glint + .004*rng.normal(size=glint.shape)
    tint = color + .011*movement - .009*glint + .00095*rng.normal(size=glint.shape)
    k = rng.uniform(.003,.0075,(8,8))*(1-.19*h**2)
    dc = rng.uniform(.26,.53,(8,8,1))*[1.16,.87,.70]
    sigma = read*rng.uniform(.72,1.32,(8,8))*.005/k
    # Mobile camera white balance residual plus channel-dependent tilt.
    global_cast = .57*cast*(osc(.23) + .82*osc(rng.uniform(.79,2.42)) + .55*osc(.084))
    # Local orientation and pigment affect the sign and magnitude of
    # the color leakage even within a registered patch.
    mu = .94 + .73*np.tanh(4*(h + rng.uniform(-.6,.6)*w))
    nu = .76*np.tanh(4*(w + rng.uniform(-.6,.6)*h)) + rng.uniform(-.7,.7)
    mu += rng.normal(0,.18,(8,8))
    nu += rng.normal(0,.18,(8,8))
    artifact = (mu*movement + nu*glint + global_cast)*.005/k
    # Moving colored shadows with little change in broadband irradiance.
    artifact += patch(.095+case*.008,.35)*(.50*osc(1.13)+.35*osc(.28))
    exposure = .12*osc(.22)+.08*osc(1.42)
    balance = .022*osc(.43)
    dc = dc*np.exp(-np.stack([exposure+balance,exposure,exposure-balance],-1))
    y = pulse[:,None,None] + artifact + sigma*rng.normal(size=glint.shape)
    depth = np.stack([shadow+tint, shadow+k*y, shadow-tint],axis=-1)
    rgb = dc*np.exp(-depth)
    missing = (rng.random(y.shape)<.04) | (patch(.17,.21)>.75)
    gaps = np.zeros(N,bool)
    for j in range(5):
        start = 147 + 137*j + rng.integers(0,37)
        gaps[start:start+rng.integers(loss-6,loss+1)] = True
    missing[gaps] = True
    rgb[missing] = 0.
    cal = np.concatenate((dc, np.broadcast_to(np.stack((k,sigma),axis=-1), (N,8,8,2))),axis=-1)
    frames = np.concatenate((rgb, cal),axis=-1)
    return frames, pulse, bpm, artifact, gaps

"""Synthetic depth contacts. No clinical data."""
import numpy as np
from scipy.signal import lfilter
from frontend import acquire

# signal, color, line, synchronous transient, sharp wave, sweep, spread, muscle, drift
PROFILES = [
 (1,1,.6,.6,1,1,1,.7,.3),
 (.76,1,.5,.4,.9,.7,1,.6,.4),
 (1,1,2.1,.3,1,.7,.8,.4,.8),
 (1,1,.4,1.8,1,.9,1,.6,.5),
 (.94,1.3,.5,.6,1.55,.8,1,.6,.6),
 (1,1,.6,.5,1,1.8,1,.8,.5),
 (1,1,.8,.9,1,1,1.45,.6,.4),
 (1,1,.4,.6,.8,1,1,1.7,.6),
 (.95,1.4,.7,.6,.8,1,1,.8,1.3),
 (1,1.5,.4,1.3,.9,1.3,.7,1,.8),
 (.9,.9,1.2,.9,1,1.4,1.2,.8,.6),
 (1.15,1.7,1,1.3,1.3,1.2,1,1.25,1)
]


def block(rng, profile, n=240):
    gain,color,line,field,sharp,sweep,spread,muscle,drift = profile
    def u(a=0,b=1):
        return rng.uniform(a,b,(n,1))
    def polarity():
        return np.sign(u()-.5)
    def spatial(a,b):
        return np.hstack([np.ones_like(a),a,b])[:,:,None]
    t = np.arange(768)[None,:] - 384
    def wave(dt, f, delta, width):
        return np.cos((np.pi/1000)*dt*(f+.5*delta*dt/width)+u(-np.pi,np.pi))
    def gauss(z):
        return np.exp(-.5*z*z)
    def noise():
        return rng.standard_normal((n,3,768))
    # broad-band electronics, slower field potentials, high frequency muscle
    x = noise()*u(2.7,4.3)[:,:,None]
    x += color*lfilter([2.3],[1,-.982],noise())
    x += drift*15*np.sin(t*u(.002,.025)+u(0,6))[:,None,:]
    hum = rng.choice([50,60],(n,1))*rng.integers(2,6,(n,1))+u(-1,1)
    x += spatial(u(.6,1.3),u(.5,1.2))*(line*u(.8,3)*wave(t,hum,u(-1,1),384))[:,None]
    x += muscle*noise()*(u(1,6)*gauss((t-u(-125,125))/u(22,90)))[:,None]
    # focal packet, adjacent phase reversal, far-field attenuation
    real = u()<.57
    spk = u()<.52
    center = rng.integers(-44,45,(n,1))
    dt = t-center
    width = u(17,43)
    carrier = wave(dt,u(125,410),sweep*u(-19,19),width)
    source = gain*u(8,21)*gauss(dt/width)*carrier
    focal = spatial(-spread*u(.12,.53),u(-.12,.18))
    x += focal*(source*real)[:,None]
    # local spike with a slow counter-wave, with independent subthreshold transients
    def spike(z):
        return gauss(z)-.46*gauss((z-2.1)/2.1)
    sharp_wave = polarity()*sharp*u(27,64)*spike((dt-u(-24,24))/u(6.5,15))
    x += focal*(sharp_wave*spk)[:,None]
    x += spatial(u(-.4,.5),u(-.2,.6))*(u(0,26)*polarity()*spike((t-u(-200,200))/u(5,16)))[:,None]
    # spatially broad packet, decaying contact resonance or broadband pop
    kind = u()
    z = dt-u(-10,10)
    pulse = np.where(kind<.44,gauss(z/u(16,54)),
                 (z>=-23)*np.exp(-np.maximum(z+23,0)/u(16,55)))
    burst = u(12,26)*pulse*wave(z,u(111,432),u(-14,14),32)
    pop = polarity()*u(35,110)*gauss((z+5)/u(1.1,3.1))
    junk = np.where(kind<.84,burst,pop)
    x += spatial(np.where(kind<.44,u(.24,1.1),u(-.1,.24)),
                 np.where(kind<.44,u(.28,1.2),u(-.15,.2)))*(junk*~real)[:,None]
    # common-mode interference may obscure a genuine event
    z = t-u(-145,145)
    x += spatial(u(.74,1.24),u(.78,1.19))*(field*u(0,13)*gauss(z/u(14,48))*
               wave(z,u(90,450),u(-15,15),32))[:,None]
    raw,band,ids,off = acquire(x)
    edges = np.rint(center+384+width*np.array([-2,2]))[ids]-off[:,None]
    target = source[ids[:,None],off[:,None]+np.arange(512)]
    return raw,band,real[ids,0],spk[ids,0],edges,target


def suite(seed):
    for i, profile in enumerate(PROFILES):
        rng = np.random.default_rng([seed,i])
        batches = [block(rng,profile) for _ in range(8)]
        yield tuple(map(np.concatenate,zip(*batches)))

"""Independent, referenced scalp voltages. Each epoch has a new source geometry."""
import numpy as np
import torch
from instrument import SCALES

# centre frequencies, rhythm spread, fast noise, event width, gap structure,
# side RMS, bad word rate and surviving word counts.
CASES = [
    ((2, 4, 12), .45, .09, .160, 2, .006, .070, (19, 27, 42)),
    ((9, 11, 21), .80, .10, .065, 3, .005, .110, (24, 24, 35)),
    ((5, 17, 32), 1.4, .12, .025, 4, .006, .095, (18, 32, 45)),
    ((1, 7, 10), .60, .08, .200, 3, .007, .120, (22, 24, 40)),
    ((4, 13, 15), .75, .11, .120, 2, .005, .085, (17, 33, 48)),
    ((8, 22, 34), 1.7, .13, .035, 4, .006, .090, (21, 29, 40)),
    ((3, 6, 24), 1.0, .10, .040, 2, .005, .110, (22, 32, 34)),
    ((2, 10, 42), 1.5, .12, .050, 3, .006, .085, (19, 30, 42)),
    ((7, 12, 19), .60, .09, .080, 4, .007, .105, (21, 26, 39)),
    ((1, 3, 6), .50, .10, .190, 2, .006, .120, (23, 24, 38)),
    ((11, 27, 38), 1.9, .13, .022, 3, .005, .080, (20, 29, 44)),
    ((4, 9, 16), .85, .11, .110, 2, .006, .105, (20, 28, 43)),
]
XY = np.array([(-.32,.9),(.32,.9),(-.43,.48),(.43,.48),(-.5,0),(.5,0),
               (-.43,-.48),(.43,-.48),(-.32,-.9),(.32,-.9),(-.79,.54),(.79,.54),
               (-.97,0),(.97,0),(-.79,-.54),(.79,-.54),(0,.55),(0,0),(0,-.55)])
CAP = np.c_[XY, np.sqrt(1-(XY**2).sum(1))]


def epoch(rng, case, n):
    bands, spread, noise, width = case[:4]
    t = np.arange(n)/200
    f = np.fft.rfftfreq(n, .005)
    normal = rng.standard_normal
    u = rng.uniform

    def unit(v):
        return v/np.linalg.norm(v, axis=-1, keepdims=True)

    def spatial(count):
        location = normal((count, 3))
        location[:, 2] = abs(location[:, 2])
        d = CAP[:, None, :] - unit(location)*u(.53,.83,(count,1))
        g = (d*unit(normal((count, 3)))).sum(2) / np.linalg.norm(d, axis=2)**3
        return g/np.linalg.norm(g, axis=0)

    def coloured(count, amplitude):
        z = np.fft.irfft(np.fft.rfft(normal((count,n))) * amplitude * (f < 74), n)
        return z / z.std(1, keepdims=True)

    background = spatial(28) @ coloured(28, (1+f**2)**(-u(.26,.46)))
    sources = []
    for j in range(12):
        freq = bands[j%3]*u(.91,1.09)
        gate = np.exp(-.5*((t-u(.3,t[-1]-.3))/u(.16,.85))**2)
        phase = 2*np.pi*(freq*t+u(-.35,.35)*(t-2)**2)+u(0,2*np.pi)
        burst = np.sin(phase)+.55*coloured(1, np.exp(-.5*((f-freq)/spread)**2))[0]
        sources.append((.25+1.7*gate)*burst*min(1,19/freq))
    x = .55*background + spatial(12) @ np.array(sources)
    dt = (t-u(.2,t[-1]-.2,(6,1)))/width
    x += spatial(6) @ (3.5*(1-dt**2)*np.exp(-.5*dt**2))
    x += noise*coloured(19, (1+(f/38)**4)**(-.5))
    spectrum = np.fft.rfft(x)
    spectrum[:,(f>75)|(f<.5)] = 0
    x = np.fft.irfft(spectrum,n)
    return (x/x.std(1,keepdims=True)).astype('f')


def sample(m, index, seed, batch=3):
    case = CASES[index]
    gaps, sd, prob, counts = case[4:]
    gaps += 5
    counts = [(k+5)//4*4 for k in counts]
    sd *= .05
    prob *= 1.6
    rng = np.random.default_rng([seed,index])
    x = np.stack([epoch(rng,case,800) for _ in range(batch)])
    raw = x.copy()
    rows = raw.reshape(-1,50)
    # Forty percent loss, in bursts with random placement and duration.
    for row in rows:
        lengths = rng.multinomial(20-2*gaps, np.ones(gaps)/gaps)+2
        offsets = rng.multinomial(32-2*gaps, np.ones(gaps+1)/(gaps+1))
        start = 0
        for size, delay in zip(lengths, offsets):
            start += delay
            row[start:start+size] = np.nan
            start += size+2
    firmware = np.random.default_rng(730+index)
    idx = tuple(firmware.choice(64,k,replace=False) for k in counts)
    side = []
    sigma = tuple(sd*np.where(np.arange(k)<m,.021,18.) for k,m in zip(counts,(4,8,12)))
    from scipy.ndimage import convolve1d
    filtered = convolve1d(x.reshape(-1,200),np.array([1,4,6,4,1])/16,axis=-1).reshape(x.shape)
    faults = np.argsort(rng.random((batch,19,4,11)),axis=-1)<2
    cursor = 0
    for codes, ids, level in zip(m.patch_embed(torch.from_numpy(filtered)), idx, sigma):
        y = codes.numpy()[...,ids].copy()
        y += level*rng.standard_normal(y.shape)
        bad = np.repeat(rng.random((*y.shape[:-1],len(ids)//4))<prob,4,axis=-1)
        m = np.count_nonzero(level < .0001)
        end = cursor + m*200//(4*(800//y.shape[2]))
        bad[...,:m] = np.repeat(faults[...,cursor:end],4,axis=-1).reshape(*y.shape[:3],m)
        cursor = end
        y[bad] += .22*rng.standard_normal(bad.sum())
        side.append(y)
    return x, (raw, idx, tuple(side), sigma)

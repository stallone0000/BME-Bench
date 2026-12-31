"""Calibrated M1 population field, reach kinematics and array electronics."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

# movement duration, background, contact noise, dropout width, gain modulation,
# bank transient, independent faults, global interference, accent
PROFILES = [
    (43, .85, .13, 18, .34, .76, 12, .45, 'sequential'),
    (33, .93, .16, 24, .43, .90, 15, .35, 'radial'),
    (52, .94, .14, 30, .35, .80, 11, .48, 'block'),
    (39, .90, .14, 20, .39, 1.5, 13, .50, 'motion'),
    (48, .97, .15, 22, .58, .62, 12, .27, 'impedance'),
    (36, .92, .14, 18, .34, .71, 21, .37, 'pops'),
    (42, 1.1, .14, 21, .36, .78, 14, .50, 'beta'),
    (46, .90, .15, 20, .41, .85, 16, 1.30, 'reference'),
    (31, .88, .13, 24, .38, .79, 13, .47, 'ballistic'),
    (40, .95, .15, 20, .44, .75, 16, .42, 'flat'),
    (37, .95, .14, 21, .39, .88, 13, .46, 'correction'),
    (49, .93, .14, 25, .41, 1., 16, .49, 'mixed'),
]


def session(seed, index):
    r = np.random.default_rng([seed, index])
    dur, bg, eta, gap, gain, bank, bad, ref, kind = PROFILES[index]
    n, length = 14, 600
    t = np.arange(length)
    v = np.zeros((n, length, 2))
    for i in range(n):
        start = r.integers(25)
        a = r.uniform(0, 2*np.pi)
        while start < length:
            width = round(dur * r.uniform(.76, 1.23))
            a += (np.pi if kind == 'radial' and i % 2 else r.uniform(1., 5.3))
            u = np.clip((t - start)/width, 0, 1)
            pulse = (16 * u**2 * (1-u)**2 * r.uniform(.78, 1.23))[:, None]
            bend = (.75 if kind == 'correction' else .24) * r.normal()
            phi = a + bend * (u - .5)
            v[i] += pulse * np.stack([np.cos(phi), np.sin(phi)], -1)
            start += width + r.integers(6, 30)
    v /= v[:8, 50:550].std(axis=(0, 1))
    speed = np.linalg.norm(v, axis=-1, keepdims=True)

    def smooth(d, width):
        y = gaussian_filter1d(r.normal(size=(n, length, d)), width, axis=1)
        return y / y[:8].std(axis=(0, 1))

    # Distributed directional tuning, preparatory drive, slow fields and
    # amplitude-modulated sensorimotor rhythms with independent spatial maps.
    sources = [np.roll(v, -r.integers(2, 6), 1),
               .61 * np.roll(v, 3, 1), .83*(speed-1), bg*smooth(4, 6.),
               .66*bg*smooth(3, 1.65)]
    for f in [9, 17, 23]:
        phase = 2*np.pi*f*.01*t[None, :, None] + 1.8*smooth(1, 8.)
        envelope = (.72-.095*np.minimum(speed, 4))*(1.3 if kind == 'beta' else 1)
        sources.append(bg*envelope * (smooth(2, 5)*np.cos(phase) + smooth(2, 5)*np.sin(phase)))
    s = np.concatenate(sources, axis=-1)
    maps = r.normal(size=(s.shape[-1], 96))
    maps += .75*gaussian_filter1d(maps, 1., axis=1)
    field = s @ maps
    field -= field.mean(axis=2, keepdims=True)
    field /= field[:8].std(axis=(0, 1))
    field += eta * smooth(96, .72)
    field -= field.mean(axis=2, keepdims=True)
    field = field[:, 50:550]
    clean = (field-field[:8].mean((0, 1)))/field[:8].std((0, 1))
    v = v[:, 50:550]
    obs = clean[8:].copy()
    for x in obs:
        time = np.arange(500)[:, None]
        # Nonuniform, time-varying contact impedance and polarization.
        drift = np.sin(time*r.uniform(.005, .023, 96) + r.uniform(-np.pi, np.pi, 96))
        x *= 1 + gain*drift
        x += .53*gain*np.cos(.014*time+r.uniform(0, 6.28, 96))
        x += .05*r.normal(size=x.shape)
        x += ref * (np.sin(.053*time + r.uniform(0,6)) +
                    .5*np.sin(2*np.pi*r.uniform(.29,.41)*time))
        for start in range(0, 500, 48):
            sl = slice(start, start+48)
            for b in r.choice(12, 4, replace=False):
                shape = np.exp(-np.arange(len(x[sl]))/r.uniform(9, 60))
                x[sl, 8*b:8*b+8] += (bank*r.normal()*shape)[:, None]
        for start in range(0, 500, 34):
            sl = slice(start, start+34)
            j = r.choice(96, bad, replace=False)
            if kind == 'flat' or r.random() < .25:
                x[sl, j] = x[start, j]
            else:
                x[sl, j] += (r.normal(size=bad)*2.8 +
                             r.normal(size=(len(x[sl]), bad)) * r.uniform(.1, 1.8))
        for start in range(0, 500, 25):
            width = r.integers(gap//2, gap+1)
            j = ((r.integers(96)+np.arange(width)) % 96 if kind == 'block'
                 else r.choice(96, width, replace=False))
            x[start:start+25, j] = np.nan
    return clean[:8], v[:8], obs, clean[8:], v[8:]

"""Paired optical exposures. Unit optical density is 1e-3."""
import numpy as np

# Relative lamp, motion, read noise, perfusion spread, recurrence interval,
# cadence proximity, motion transients, transfer drift
PROFILES = [
    (1.6, .7, 1., .22, 4, 0, 0, .025),
    (.8, 1.6, 1., .22, 3, 0, 1, .03),
    (1., 1., 1.6, .18, 6, 0, 0, .02),
    (1., 1.3, .8, .42, 3, 1, 0, .04),
    (1.3, 1., 1.1, .38, 2, 0, 0, .033),
    (1., 1.1, 1., .3, 4, 1, 1, .055),
    (1.2, 1.2, 1.2, .25, 6, 0, 1, .04),
    (1.4, .9, .9, .4, 3, 1, 0, .05),
    (.9, 1., 1.4, .4, 2, 1, 1, .025),
    (1.2, 1.4, 1., .16, 4, 0, 0, .045),
    (1.1, 1.1, .8, .32, 6, 1, 1, .065),
    (1.35, 1.25, 1.25, .32, 3, 1, 1, .035),
]
T = np.arange(300) / 30


def unit(x):
    return (x - x.mean(0)) / x.std(0)


def stream(rng, profile):
    light, motion, noise, spread, interval, near, burst, drift = profile
    drift *= .35
    n, u = rng.standard_normal, rng.uniform
    rate = u(1, 2.1)
    for j in range(12):
        # Camera changes, then a return to an earlier configuration.
        if j % interval == 0:
            skin = np.clip(1 + spread*n(8), .35, 1.75)
            rgb = np.array([u(.29,.51), 1., u(.16,.36)])
            pulse = np.zeros((10,3))
            pulse[:8] = (skin / skin.mean())[:,None] * rgb * (1+.052*n((8,3)))
            pulse /= pulse[:8,1].mean()
            lamp = np.stack([np.ones(3), [1.,u(-.55,.85),-1.]])
            a = lamp[:,None,:] * u(.65,1.35,(2,10,1)) + .13*n((2,10,3))
            b = n((2,10,1)) * u(.6,1.4,(2,1,3)) + .25*n((2,10,3))
            b[:,8:] *= .2
            mixing = np.concatenate([a,b]).reshape(4,30)
            sigma = noise * u(.29,.79,30) * u(.6,1.45,(10,1)).repeat(3,1).ravel()
            if j == 0:
                initial = pulse, mixing, sigma
            elif interval < 6 and j + interval == 12:
                pulse, mixing, sigma = initial
        rate = np.clip(rate + .12*n(), .94, 2.38)
        mixing = mixing + drift * .55 * n((4,30))

        def expose(mix, calibrating=False):
            freq = rate + u(-.06,.06) + u(-.14,.14)*(T/5-1) + .04*np.sin(1.7*T)
            phase = u(0,6.28) + 2*np.pi*np.cumsum(freq)/30
            p = unit((np.sin(phase) + u(.14,.32)*np.sin(2*phase+.5)
                      + .07*np.sin(3*phase+1)) * (1+.14*np.sin(1.4*T)))
            f = u(.72,2.9,4)
            if near:
                f[2] = rate + u(-.12,.12)
            angle = 2*np.pi*T[:,None]*f + u(0,6.28,4) + .3*np.sin(2*T[:,None])
            z = np.sin(angle) + .24*np.cos(2*angle) + .75*np.sin(T[:,None]*u(.6,3,4))
            if burst:
                z[:,2:] *= .2 + 3*np.exp(-((T[:,None]-u(2,8,2))/.85)**2)
            # Exposure flicker and subframe tracking jitter.
            z = unit(z + n(z.shape)*u(.16,.37,4)) * [3.6*light,1.9*light,2.5*motion,1.7*motion]
            if calibrating and (j % interval or (interval < 6 and j > 0 and j + interval == 12)):
                z[:, rng.integers(4)] *= u(.008,.06)
            return (p, z[:,:2] @ mix[:2], z[:,2:] @ mix[2:],
                    unit(n((300,30)))*sigma)

        p, l, m, e = expose(mixing, True)
        x = p[:,None]*pulse.ravel() + l + m + e
        yield x.reshape(300,10,3), pulse.ravel(), expose(mixing + drift*n((4,30)))

"""Deterministic wrist phantoms, SI acceleration units."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

# cadence drift, impact, line strength, cross-axis spread, noise,
# oscillator wander, duty, shock count, orientation wobble, frequency centre
REGIMES = [
    (.08, .5, .8, .06, .12, .18, .66, 2, .05, 5.1),
    (.23, .6, 1., .05, .11, .12, .58, 3, .06, 4.5),
    (.12, 1.9, .6, .06, .14, .15, .64, 5, .05, 5.3),
    (.07, .6, 1.6, .04, .10, .13, .62, 2, .05, 5.6),
    (.12, .5, .7, .17, .13, .14, .66, 2, .05, 5.2),
    (.09, .5, .7, .06, .26, .12, .68, 2, .04, 5.4),
    (.10, .7, .8, .06, .12, .35, .63, 3, .05, 4.6),
    (.09, .7, .85, .06, .12, .16, .42, 3, .05, 5.1),
    (.12, .7, .8, .06, .13, .17, .66, 12, .05, 5.3),
    (.10, .6, .8, .07, .13, .16, .71, 2, .15, 5.5),
    (.10, .7, .8, .08, .15, .17, .60, 3, .06, 4.15),
    (.14, .8, .95, .07, .15, .19, .65, 4, .07, 6.0),
    (.12, .6, .55, .16, .24, .17, .67, 2, .06, 5.25),
    (.22, .65, .68, .14, .23, .19, .71, 3, .08, 5.85),
    (.095, .45, .56, .08, .26, .13, .61, 4, .065, 4.7),
    (.10, .7, .62, .07, .23, .18, .7, 3, .12, 5.5),
]


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def phantom(seed, regime, case):
    drift, hit, line, spread, noise, wander, duty, shocks, wobble, center = REGIMES[regime]
    rng = np.random.default_rng([seed, regime, case])
    u = rng.uniform
    fs = (100, 200)[case % 2]
    n = 21 * fs
    t = np.arange(n) / fs
    tau = 2 * np.pi
    d = unit(rng.normal(size=3))
    grav = unit(rng.normal(size=3))
    base = np.clip(center + u(-.55, .55), 4, 6.25)
    scale = (.32, .45, .6, .76)[case // 2 % 4]
    observations, sources = [], []

    def osc(hz):
        return np.sin(tau * hz * t + u(0, tau))

    def phase(rate):
        return tau * np.cumsum(rate) / fs + u(0, tau)

    def pulse(times, width):
        beat = np.zeros(n)
        np.add.at(beat, np.minimum((fs*times).astype(int), n-1), 1.)
        return gaussian_filter1d(beat, fs * width) * fs * width * np.sqrt(tau)

    # Three distinct motions. Exclude nearly parallel sensor trajectories
    # and unobservable geometries in the programmed calibration rig.
    while True:
        directions = unit(rng.normal(size=(3, 3)))
        if np.max(abs(directions @ d)) < .88 and np.linalg.svd(
                np.cross(directions, d), compute_uv=False)[1] > .5:
            break
    for j, v in enumerate(directions):
        side = unit(np.cross(v, rng.normal(size=3)))
        # Tilt of gravity plus translational acceleration and overtones.
        rate = (u(.78, 1.12), u(.33, .49), u(.38, .6))[j]
        cycle = phase(rate * (1 + drift*osc(u(.065, .21)) + .04*osc(.38)))
        lift = np.sin(cycle) + .26*np.sin(2*cycle+.3)
        g = 9.81 * unit(grav + ((.145 + .022*j)*lift)[:, None]*side)
        motion = (u(1.3, 2.4)*lift + .4*np.sin(2*cycle+2))[:, None]*v
        # Task-related vibration with changing intensity and cadence.
        h = round(u(3.8, 6.6)/rate)
        envelope = .55 + .26*osc(.15) + .14*osc(.32)
        angle = h*cycle+u(0, tau)
        artifact = line*envelope*(np.sin(angle)+.52*np.sin(2*angle+.7))
        motion += artifact[:, None]*unit(v - (spread+.08) * side)
        contacts = t[np.flatnonzero(np.diff(np.floor(cycle / (np.pi if j == 0 else tau))))]
        motion += hit * pulse(contacts, .033)[:, None] * unit(v+.25*side)
        vibration = np.zeros((n, 3))
        for start in u(0, t[-1], shocks):
            dt = t-start
            ring = np.exp(-np.maximum(dt, 0)/.105)*np.cos(tau*u(4, 12)*dt)
            vibration += (u(1.1, 3.2)*ring*(dt >= 0))[:, None]*unit(rng.normal(size=3))
        # One wrist, slowly varying tremor axis and instantaneous frequency.
        w = unit(d + wobble * (unit(rng.normal(size=3)) +
                               osc(.13)[:, None]*unit(rng.normal(size=3))))
        freq = base + u(-.09, .09) + wander*(osc(u(.065, .16))+.43*osc(.37))
        carrier = np.sin(phase(freq))
        start = u(0, 9)
        on = ((t+start) % u(8.4, 10.6)) < 9.4*duty
        amp = gaussian_filter1d(on.astype(float), .14*fs)
        amp *= scale * u(.78, 1.15) * (1+.24*osc(.25)+.12*osc(.52))
        tremor = (amp * carrier)[:, None] * w
        bias = rng.normal(0, .15, 3) + .09*osc(.07)[:, None]*side
        raw = g + motion + vibration + bias + tremor + rng.normal(0, noise, (n, 3))
        observations.append(np.round(raw, 3))
        sources.append(tremor)
    return fs, np.array(observations), np.array(sources)

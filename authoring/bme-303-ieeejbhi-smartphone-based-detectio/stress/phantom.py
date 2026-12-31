"""Dual microphone breathing phantoms, native grid 4 kHz."""
import numpy as np
from scipy import signal as sig

N = 12000
t = np.arange(N) / 4000
pi = np.pi
# voice / broadband, noise strength, seal motion rate, reflection, leakage, floor, chest bandwidth
REGIMES = [
    (.3, .9, 1.2, .15, .06, .012, 230),   # whisper
    (2.6, 1.4, 1.3, .20, .09, .014, 270), # competing voiced sound
    (.6, 1.7, 4.8, .17, .07, .018, 250),  # sliding contact
    (.7, 1.1, 2.4, .54, .10, .013, 305),  # cavity echo
    (1.6, .8, 2.8, .22, .24, .012, 265),  # acoustic shunt
    (.4, 1.4, 3.6, .45, .13, .011, 185),  # muffled
    (1.3, 1.6, 2.1, .30, .14, .028, 335), # high self noise
    (2.1, 1.3, 3.6, .36, .18, .017, 210), # voice and seal
    (.3, 2.1, 2.3, .38, .09, .017, 310),  # strong friction
    (2.8, .8, 4.1, .32, .16, .014, 320),  # tonal flutter
    (.5, 1.0, 1.7, .50, .20, .020, 205),   # loose microphone
    (1.1, 1.7, 4.3, .48, .19, .020, 285), # mixed
]


def unit(x):
    return x / np.sqrt(np.mean(x*x))


def case(rng, regime, index):
    voice, level, rate, reflect, leak, floor, color = REGIMES[regime]
    u, noise = rng.uniform, rng.standard_normal

    def filtered(x, lo, hi):
        return unit(sig.sosfilt(sig.butter(3, (lo, hi), 'bandpass', fs=4000, output='sos'), x))

    def cycle(freq):
        return np.sin(2*pi*freq*t + u(0, 2*pi))

    def lung(band, kind):
        env = .15 + (.5 + .5 * cycle(u(.47,.85)))**1.6
        bell = (1 + cycle(u(1.4,2.1)))**8 / 256
        base = unit(env * (filtered(noise(N), 65, band)
                    + .18 * filtered(noise(N), 140, 640)) + .23 * bell * cycle(u(50,85)))
        w, c = np.zeros(N), np.zeros(N)
        if kind & 1:
            f = u(240,690) + u(10,50)*cycle(u(.45,1.2))
            phase = 2*pi*np.cumsum(f)/4000
            for a in (u(.38,.9),u(1.8,2.45)):
                w += u(.65,1.3) * np.exp(-((t-a)/u(.12,.29))**4) * (np.sin(phase)+.14*np.sin(2*phase))
        if kind & 2:
            for a in rng.choice(np.arange(400,11500,320), size=11, replace=False):
                d = np.arange(160)/4000
                c[a:a+160] += u(1.8,4.1)*np.exp(-d/u(.003,.008))*np.sin(
                    2*pi*(u(340,820)*d + .45*(1-np.exp(-d/.002))))
        return base+w+c, w, c

    kind = index % 4
    s, w, c = lung(color*u(.9,1.1), kind)
    scope = lung(color*.79, kind)[0]
    # Burst-modulated air/rub bed plus harmonic interferer
    envelope = .06 + .94*(.5 + .5*cycle(u(.8,1.5)))**2
    f = u(115,245) + u(9,48)*cycle(u(.6,1.7))
    phase = 2*pi*np.cumsum(f)/4000
    speech = sum(np.sin(k*phase+u(0,6.28))/k**.7 for k in range(1,8))
    friction = filtered(noise(N), 80, u(560,1400)) + .53*noise(N)
    n = level*unit(envelope*(friction + voice*speech*(.7+.3*cycle(u(2,4)))))
    def motion():
        return .32*cycle(rate*u(.71,1.12)) + .12*cycle(rate*u(1.5,2.2))
    path = (1+motion())*n
    for j, gain in enumerate((.32, reflect, -.52*reflect)):
        lag = rng.integers(1+3*j,4+3*j)
        path[lag:] += gain*(1+motion()[lag:])*n[:-lag]
    ambient = n + leak*u(.85,1.15)*s + floor*noise(N)
    contact = s + path + floor*noise(N)
    # Unreferenced chest-wall disturbance local to the contact microphone.
    contact += .026*unit((.4+envelope)*filtered(noise(N), 45, 265))
    g = u(.015,.035)
    signals = sig.resample_poly(g*np.stack([contact,ambient,s,s-w-c]),12,1,axis=-1)
    # Room hiss above the common passband
    high = noise((2,144000))
    signals[:2] += .035*g*np.diff(high,axis=1,prepend=0)
    signals = signals.astype(np.float32)
    masks = np.stack([np.abs(w)>.2, np.abs(c)>.32, envelope>.6, envelope<.15])
    return signals[:2].copy(), (g*scope).astype(np.float32), signals[2:].copy(), masks

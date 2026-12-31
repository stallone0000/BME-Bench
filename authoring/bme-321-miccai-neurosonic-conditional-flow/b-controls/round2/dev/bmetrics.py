"""Role B independent implementation of the CONTRACT.md acoustic endpoint."""
import numpy as np

Q = (1, 4, 8, 12)
CEIL = dict(spec=(0.0484, 0.0585), db=(0.604, 0.680), diff=(0.0915, 0.126), hi=(0.050, 0.0665), drift=(0.0118, 0.0234))


def synth(a):
    a = np.asarray(a, dtype=np.float64)
    N = a.shape[1]
    j = np.arange(128 * N)
    pos = j / 128.0
    i0 = np.minimum(np.floor(pos).astype(np.int64), N - 1)
    i1 = np.minimum(i0 + 1, N - 1)
    fr = np.where(i0 >= N - 1, 0.0, pos - i0)
    phi = 2 * np.pi * (j % 32) / 32.0
    out = np.zeros(128 * N)
    for b in range(4):
        gb = (1 - fr) * a[b, i0] + fr * a[b, i1]
        out += gb * (np.sin(Q[b] * phi) + 0.5 * np.sin((Q[b] + 1) * phi))
    return out


def spec(a):
    s = synth(a)
    N = a.shape[1]
    starts = np.arange(0, 128 * N - 256 + 1, 128)
    idx = starts[:, None] + np.arange(256)[None]
    fr = s[idx] * np.hanning(256)[None]
    return np.abs(np.fft.rfft(fr, n=256, axis=1)) / 64.0


def R(z):
    z = np.asarray(z, dtype=np.float64)
    return float(np.sqrt(np.mean(z * z)))


def errors(y, g, d, dstar):
    Sy, Sg = spec(y), spec(g)
    return dict(
        spec=R(Sy - Sg) / R(Sg),
        db=R(20 * np.log10((Sy + 0.01) / (Sg + 0.01))),
        diff=R(np.diff(y - g, axis=1)) / R(np.diff(g, axis=1)),
        hi=R(y[2:] - g[2:]) / R(g[2:]),
        drift=R(np.asarray(d) - dstar),
    )

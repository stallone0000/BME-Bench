import numpy as np
from scipy.optimize import minimize


def panels(ns):
    a, b = np.indices(np.add(ns, 1)).reshape(2, -1)[:, 1:-1] / np.array(ns)[:, None]

    def focus(i, j):
        return np.sqrt(0.01 + np.exp(-24 * ((a - i) ** 2 + (b - j) ** 2)))

    common = [focus(0, 0), focus(0.5, 0), focus(0, 0.5)]
    l = np.array(common + [focus(0.9, 0.25), focus(0.25, 0.9)])
    r = np.array(common + [focus(1, 0), focus(0, 1)])
    return l, r


def transpose(x):
    return x.swapaxes(-1, -2)


def setup(ns, x, r):
    l, h = panels(ns)
    a = x * l[:, :, None] * h[:, None, :]
    norm = np.linalg.norm(a, axis=(1, 2))
    a = a / norm[:, None, None]
    s = (np.linalg.svdvals(a)[:, :r] ** 2).sum(1)
    return l, h, a, s, norm


def prepare(ns, x, r):
    l, h, a, s, norm = setup(ns, x, r)
    s[1:] = (np.linalg.svdvals(a[1:])[:, : 2 * r] ** 2).sum(1)
    return l, h, a, s, norm


def basis(x, r):
    return np.linalg.eigh((x @ transpose(x)).sum(0))[1][:, -r:]


def encode(z, x, data):
    u, v = z
    l, h, _, _, _ = data
    p = l[:, :, None] * u
    q = h[:, :, None] * v
    a = x * l[:, :, None] * h[:, None, :]
    left = np.linalg.pinv(p) @ a
    right = a @ transpose(np.linalg.pinv(q))
    c = left @ transpose(np.linalg.pinv(q))
    du = (right - p @ c) / l[:, :, None]
    dv = (transpose(left) - q @ transpose(c)) / h[:, :, None]
    return u, v, c, du[1:], dv[1:]


def pack(x, f, ns, r):
    u, _, v = np.linalg.svd(x[0])
    return encode((u[:, :r], v[:r].T), x, prepare(ns, x, r))

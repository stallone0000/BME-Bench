import numpy as np
from engine.optimization import Optimization


def banks(c):
    b, ny, nx = c["shape"]
    y, x = np.mgrid[-1 : 1 : complex(ny), -1 : 1 : complex(nx)].reshape(2, -1)
    profiles = np.stack([np.ones(len(x)), np.exp(-1.8 * (x * x + y * y)), x, y], axis=1)
    P = np.kron(np.eye(b), profiles / np.linalg.norm(profiles, axis=0))
    roi = []
    for k in range(4):
        w = c["cc"] * (c["region"] == k)
        offsets = c["xyz"] - np.average(c["xyz"], weights=w, axis=0)
        roi.append(w[:, None] * np.column_stack((np.ones(len(w)), offsets)))
    G = np.hstack(roi)
    return P, G / np.linalg.norm(G, axis=0)


def clinical(c, S, H, W, x):
    opt = Optimization(c)
    opt.create_problem(S, H, W, [1] * 6)
    v = opt.vars
    v["x"].value = x
    v["Wx"].value = W @ x
    d = opt.dose.value
    unit = c["rx"] / c["fractions"]
    diff = d[c["region"] == 0] - unit
    v["dO"].value = diff.clip(min=0)
    v["dU"].value = (-diff).clip(min=0)
    excess = max(np.max(q.violation()) for q in opt.constraints) / unit
    obj = np.array([z.value for z in opt.obj]) / unit**2
    return d / unit, excess, np.sqrt(obj[:2].sum()), np.sqrt(obj[2:] @ [0.4, 0.32, 0.28, 2.0])


def score(c, A, S, H, W, x):
    B = S.toarray() + H @ W
    E = A - B
    P, G = banks(c)
    norm = np.linalg.norm
    d, vi, t, n = clinical(c, S, H, W, x)
    truth, va, t, n = clinical(c, A, np.zeros_like(H), np.zeros_like(W), x)
    metrics = np.array(
        [
            norm(E) / norm(A),
            norm(E @ P) / norm(A @ P),
            norm(E.T @ G) / norm(A.T @ G),
            norm(d - truth) / norm(truth),
            t,
            n,
        ]
    )
    return metrics, np.array(
        [vi, va, np.min(truth[c["region"] == 0]), np.mean(truth[c["region"] == 0] >= 0.90), d.min()]
    )

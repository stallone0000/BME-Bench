"""Condensed remaining-course problem in units of nominal fraction dose."""

import clarabel
import numpy as np
import scipy.sparse as sp

from .optimization import neighbors


def schedule(c, B):
    F = c["fractions"]
    start = c.get("step", 0)
    length = F - start
    m, n = B.shape
    _, h, w = c["shape"]
    step = c.get("transfer")
    first = B if step is None else B @ step
    prior = c.get("delivered", np.zeros(m))
    region = c["region"]
    target = region == 0
    dx, dy, ny, nx = neighbors(c["shape"])
    smooth = (1.2 / nx * (dx.T @ dx) + 0.8 / ny * (dy.T @ dy)).toarray()
    weights = np.zeros(m)
    for k, p in enumerate([0.4, 0.32, 0.28], 1):
        mask = region == k
        weights[mask] = p / mask.sum()
    # Balance instantaneous uniformity with terminal recovery.
    # Only the present registration is known. Reserve for lower future output when row openings bind.
    # Keep the next slot explicit and represent later slots by their mean.
    # Only the first row is committed. Rebuild the forecast at every step.
    groups = np.array_split(c["windows"][start:], [1, 2])[:min(3, length)]
    count = np.array([len(group) for group in groups])
    matrices = [first] + [0.92 * B] * (len(groups) - 1)
    goal = start + length - prior[target]
    path = np.hstack([k * M[target] for k, M in zip(count, matrices)])
    cost = 1.0
    # Short courses leave fewer opportunities to correct accumulated dose.
    terminal = 4.15 * (19.0 + 54.0 / F) / length
    reg = 10.0
    Q = terminal * (path.T @ path) / target.sum()
    f = -terminal * (goal @ path) / target.sum()
    for j, M in enumerate(matrices):
        s = slice(j * n, (j + 1) * n)
        Q[s, s] += count[j] * (cost * (M[target].T @ M[target]) / target.sum() + reg * (
            M.T @ (weights[:, None] * M) + smooth
        ))
        f[s] -= count[j] * cost * M[target].mean(0)

    # Epigraph of positive horizontal increments, including the first opening.
    N = len(groups) * n
    diff = sp.diags(
        [-np.tile(np.r_[np.ones(w - 1), 0], N // w)[:-1], np.ones(N)], [-1, 0]
    )
    rows = sp.kron(sp.eye(N // w), np.ones((1, w)))
    I = sp.eye(N)
    A = sp.bmat([[-I, None], [diff, -I], [None, -I], [None, rows]], format="csc")
    slots = np.concatenate([group.mean(0) for group in groups]).repeat(h)
    rhs = np.r_[np.zeros(3 * N), slots - 1e-6]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    P = sp.block_diag((sp.triu(Q), sp.csc_matrix((N, N))), format="csc")

    def safety(x):
        # Tangent planes for the hottest volume of the accumulated quadratic dose.
        unit = c["rx"] / F
        for k in (1, 2):
            q = region == k
            a = c["ab"][k - 1]
            v = c["cc"][q]
            doses = np.array([M[q] @ row for M, row in zip(matrices, x)])
            hist = np.maximum(prior[q], c.get("predicted", prior)[q])
            past2 = np.maximum(
                c.get("squares", np.zeros(m))[q],
                c.get("predicted_squares", np.zeros(m))[q],
            )
            total = hist + count @ doses
            span = start + length
            avg = v / v.sum()
            margin = 0.001 + (0.004 if length > 1 else 0)
            excess = avg @ total - span * (c["mean_gy"][k - 1] / c["rx"] - margin)
            if excess > 1e-6:
                yield np.hstack([k * (avg @ M[q]) for k, M in zip(count, matrices)]), excess
            bio = (a * total + unit * (past2 + count @ (doses * doses))) / (a + unit)
            ids = np.argsort(-bio)
            mass = 0.1 * v.sum()
            tail = np.zeros_like(v)
            tail[ids] = (
                np.minimum(v[ids], (mass - np.r_[0, np.cumsum(v[ids])[:-1]]).clip(0))
                / mass
            )
            excess = tail @ bio - span * (c["hot"][k - 1] - 2 * margin)
            if excess > 1e-5:
                deriv = count[:, None] * tail * (a + 2 * unit * doses) / (a + unit)
                yield np.hstack([g @ M[q] for g, M in zip(deriv, matrices)]), excess

    for iteration in range(6):
        result = clarabel.DefaultSolver(
            P,
            np.r_[f, np.zeros(N)],
            A,
            rhs,
            [clarabel.NonnegativeConeT(rhs.size)],
            settings,
        ).solve()
        if result.status not in (
            clarabel.SolverStatus.Solved,
            clarabel.SolverStatus.AlmostSolved,
        ):
            if not iteration:
                raise ValueError(result.status)
            break
        x = np.array(result.x[:N]).reshape(len(groups), n).clip(0, c["cap"] * F / c["rx"])
        cuts = list(safety(x))
        if not cuts:
            break
        grad, excess = map(np.array, zip(*cuts))
        rhs = np.r_[rhs, grad @ x.ravel() - excess]
        A = sp.vstack(
            [A, sp.hstack([sp.csc_matrix(grad), sp.csc_matrix(grad.shape)])],
            format="csc",
        )
    panel = x.reshape(-1, w)
    used = np.maximum(0, np.diff(panel, axis=1, prepend=0)).sum(1)
    panel *= np.minimum(1, (slots - 1e-8) / np.maximum(used, 1e-12))[:, None]
    return np.repeat(x, count, axis=0)

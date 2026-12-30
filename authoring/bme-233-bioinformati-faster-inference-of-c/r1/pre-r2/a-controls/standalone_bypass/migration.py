"""Continuous migration on one connected block."""

import numpy as np
import scipy.sparse as sps


def terms(aux):
    """One-dimensional drift, two directed exchanges and mutation factors."""
    pops = list(aux["drift"])
    drift = [{pop: aux["drift"][pop]} for pop in pops]
    migration = []
    for (p1, p2), (u1, u2) in aux["mig"].items():
        migration.append(({p1: u1[0], p2: u1[1]}, {p2: u2[1]}))
    mutation = [{k: v} for k, v in aux["mut"].items()]
    return drift, migration, mutation


from scipy.integrate import solve_ivp


def lift_cm(aux, epochs):
    from collections import OrderedDict
    from .operators import lift_cm_aux

    axes = OrderedDict((p, aux["drift"][p].shape[0]) for p in "AB")
    aux = lift_cm_aux(axes, [("A", "B"), ("B", "A")])
    drift, exchange, mutation = terms(aux)
    ia, ib = [sps.eye(a.shape[0]) for a in aux["drift"].values()]

    def full(t):
        return sps.kron(t.get("A", ia), t.get("B", ib), format="csr")

    ops = [full(t) for t in drift] + [full(a) + full(b) for a, b in exchange]
    ops = np.stack([x.toarray()[1:-1, 1:-1] for x in ops])
    b = sum(map(full, mutation)).toarray()[1:-1, 0]
    d = b.size

    # Carry an extra column with the particular solution in units of total time.
    y = np.zeros((5, d, d + 1))
    y[0, :, :d] = np.eye(d)
    total = epochs[:, 0].sum()
    for row in epochs[::-1]:
        dt = row[0]
        rates = row[1:].reshape(4, 2).copy()
        rates[:2] = 0.25 / rates[:2]
        slope = np.log(rates[:, 0] / rates[:, 1])
        start = dt * rates[:, 1]

        def rhs(s, flat):
            z = flat.reshape(y.shape)
            blocks = (start * np.exp(slope * s))[:, None, None] * ops
            dz = blocks.sum(0) @ z
            dz[0, :, -1] += b * (dt / total)
            local = blocks @ z[0]
            dz[1:3] -= local[:2]
            dz[3:] += local[2:]
            return dz.ravel()

        res = solve_ivp(
            rhs,
            (0.0, 1.0),
            y.ravel(),
            method="DOP853",
            t_eval=[1.0],
            rtol=1e-12,
            atol=3e-15,
        )
        if not res.success:
            raise ArithmeticError(res.message)
        y = res.y[:, -1].reshape(y.shape)
    return y[:, :, :d].copy(), y[:, :, -1] * total

"""Robust elective field selection and partial-volume inverse planning."""
import numpy as np
from scipy.optimize import linprog

bits = np.arange(256)[:, None] >> np.arange(7, -1, -1) & 1
sizes = bits.sum(axis=1)
limits = np.array([.159, .162, .151, 1.378, .580])


def fields(c, m):
    positive = (c["scans"] == 1).any(axis=0)
    credible = np.quantile(m, .975, axis=0) < c["tau"]
    return np.flatnonzero(credible & (bits >= positive).all(axis=1))


class Delivery:
    """One common fluence vector and one upper envelope per organ subregion."""

    def __init__(self, c, k):
        n = len(c["bath"])
        self.n = n
        self.organ = c["organ"]
        self.bath = c["bath"]
        self.k = k
        target = c["target"].reshape(-1, n)
        cord = c["cord"].reshape(-1, n)
        self.fixed = np.block([
            [target, np.zeros((len(target), 36))],
            [cord, np.zeros((len(cord), 36))],
            [self.organ.reshape(-1, n), -np.tile(np.eye(36), (3, 1))],
        ])
        self.upper = np.repeat([1.32, .65, 0.], [len(target), len(cord), 108])
        self.bounds = [(0., 1.5)] * n + [(0., .95)] * 36
        # Estimate each column separately to seed the active volumes.
        # Even this first solve must obey every setup and tissue constraint.
        low = np.sort(self.organ.max(axis=0), axis=1)[:, :8, :]
        self.initial = np.r_[low.sum(axis=(0, 1)) + .02 * self.bath, np.zeros(36)]

    def plans(self, f):
        included = np.tile(bits[f].repeat(3), 3).astype(bool)
        coverage = self.fixed[:len(included)][included]
        matrix = np.vstack([self.fixed, -coverage])
        rhs = np.r_[self.upper, -np.ones(len(coverage))]
        cost = self.initial
        seen = set()
        for _ in range(6):
            sol = linprog(cost, matrix, rhs, bounds=self.bounds, method="highs-ds")
            if not sol.success:
                return
            w = sol.x[:self.n]
            dose = (self.organ @ w).max(axis=0)
            keep = np.argsort(dose, axis=1, kind="stable")[:, :8]
            spared = np.take_along_axis(dose, keep, axis=1).mean(axis=1)
            yield w, np.r_[100 * spared / self.k**2, self.bath @ w / self.k]

            # Freeze the active volumes only for the next LP. Always evaluate
            # the resulting mixture with its own worst setups and lowest eight.
            active = np.zeros_like(dose)
            np.put_along_axis(active, keep, 1., axis=1)
            key = active.tobytes()
            if key in seen:
                break
            seen.add(key)
            # Organ scores scale as 1/K² and bath as 1/K.
            cost = np.r_[.36 * self.k * self.bath, active.ravel()]


def candidates(valid, risk):
    size = sizes[valid]
    for count in (size.min(), size.min() + 1):
        group = valid[size == count]
        yield from group[np.argsort(risk[group], kind="stable")[:3]]


def optimize(c, m):
    valid = fields(c, m)
    # The floor on K affects scoring only. Zero exposure is feasible here.
    if valid[0] == 0:
        return 0, np.zeros_like(c["bath"], dtype=np.float64)
    k = sizes[valid].min()
    risk = m.mean(axis=0) / c["tau"]
    delivery = Delivery(c, k)
    best = np.inf
    result = None
    shortlist = list(candidates(valid, risk))
    for f in shortlist:
        for w, exposure in delivery.plans(f):
            loss = np.r_[exposure, risk[f]] / limits
            # The initial LP already favors sparing. Give integral dose and
            # the risk removed by an expansion more weight in field selection.
            score = loss[:3].mean() + 14 * (loss[3] + .39 * loss[4])
            if score < best:
                best, result = score, (int(f), w)
    if result is not None:
        return result

    # Diagnostic eligibility alone does not guarantee physical feasibility.
    for f in valid:
        if f not in shortlist:
            for w, _ in delivery.plans(f):
                return int(f), w
    raise ValueError("No diagnostically eligible field has a feasible delivery")

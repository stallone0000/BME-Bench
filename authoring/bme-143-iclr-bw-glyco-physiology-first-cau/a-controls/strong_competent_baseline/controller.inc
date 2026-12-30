    def infuse(self, inp, estimates):
        p = self.phys
        obs = self.observer
        q0, q1 = obs.pipe
        return _opt_r1(
            obs.st, obs.cov, obs.sd, q0, q1,
            p.u_basal, p.isf_0, kinetics(p), self._prev_u_rate,
        )


import math
from numba import njit


@njit
def _mpc_cost(st, q0, q1, b_nom, f, kin, prev, a, d):
    ti = min(84.0, max(30.0, kin[0] * st[9]))
    tm = min(66.0, max(18.0, kin[3] * st[10]))
    bt = b_nom * st[8]
    s = f * st[7]
    d_base = 5.0 * f * bt
    val = 1.15 * (a - prev) ** 2 + 0.30 * (d - a) ** 2 + 0.08 * (d - d_base) ** 2
    x = st[:7].copy()
    inv_5f = 1.0 / (5.0 * f)
    for k in range(50):
        if k == 0:
            u = q0
        elif k == 1:
            u = q1
        elif k == 2:
            u = a * inv_5f
        elif k < 9:
            u = d * inv_5f
        else:
            u = bt
        x = physio_step_rk2(x, u, bt, 5.0, s, ti, kin[1], kin[2], tm, kin[4], kin[5], kin[6], kin[7], 1)
        g = max(15.0, x[3])
        lg = math.log(g)
        fm = 3.5506 * (lg ** 0.8353 - 3.7932)
        fh = 1.509 * (lg ** 1.084 - 5.381)
        val += 10.0 * fm * fm + (8.0 * fh * fh if fh > 0.0 else 0.0)
        if g < 98.0:
            val += 0.03 * (98.0 - g) ** 2
    return val + 0.01 * (x[3] - 115.0) ** 2


@njit
def _safe_nadir(x0, q0, q1, bt, s, ti, tm, kin, dose, f):
    x = x0.copy()
    nadir = 600.0
    inv_5f = 1.0 / (5.0 * f)
    for k in range(52):
        if k == 0:
            u = q0
        elif k == 1:
            u = q1
        elif k == 2:
            u = dose * inv_5f
        else:
            u = 0.0
        x = physio_step_rk2(x, u, bt, 5.0, s, ti, kin[1], kin[2], tm, kin[4], kin[5], kin[6], kin[7], 1)
        if k >= 2 and x[3] < nadir:
            nadir = x[3]
    return nadir


@njit
def _opt_r1(st, cov, sd, q0, q1, b_nom, f, kin, prev_u):
    prev = prev_u * 5.0 * f
    bt = b_nom * st[8]
    a, d = prev, 5.0 * f * bt
    best = _mpc_cost(st, q0, q1, b_nom, f, kin, prev, a, d)
    for delta in (12.0, 6.0, 3.0, 1.5, 0.75, 0.375):
        aa, dd = a, d
        for da, db in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            na = min(48.0, max(0.0, aa + da * delta))
            nd = min(48.0, max(0.0, dd + db * delta))
            if na == aa and nd == dd:
                continue
            v = _mpc_cost(st, q0, q1, b_nom, f, kin, prev, na, nd)
            if v < best:
                best, a, d = v, na, nd
    ti = min(84.0, max(30.0, kin[0] * st[9]))
    tm = min(66.0, max(18.0, kin[3] * st[10]))
    si_rob = min(1.65, st[7] + 0.16 + math.sqrt(max(0.0, cov[7, 7]))) * f
    bt_rob = b_nom * max(0.65, st[8] - 0.05 - 0.6 * math.sqrt(max(0.0, cov[8, 8])))
    floor = 80.0 + min(24.0, 0.65 * sd)
    z = st[:7].copy()
    z[5] *= 0.78
    z[6] *= 0.78
    if _safe_nadir(z, q0, q1, bt_rob, si_rob, ti, tm, kin, a, f) < floor:
        lo, hi = 0.0, a
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            if _safe_nadir(z, q0, q1, bt_rob, si_rob, ti, tm, kin, mid, f) >= floor:
                lo = mid
            else:
                hi = mid
        a = lo
    return a / (5.0 * f)

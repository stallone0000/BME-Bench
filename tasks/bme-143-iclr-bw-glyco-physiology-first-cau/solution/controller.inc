    def infuse(self, inp, estimates):
        p = self.phys
        obs = self.observer
        q0, q1 = obs.pipe
        if inp.step_idx == 0 or not hasattr(self, "_plan"):
            self._plan = np.full(14, 5.0 * p.isf_0 * p.u_basal, dtype=np.float64)
        self._plan = _infuse_r1_mpc(
            obs.x,
            obs.si_hat,
            obs.b_mult_hat,
            obs.ti_mult_hat,
            obs.tm_mult_hat,
            obs.post_cov,
            obs.spread,
            obs._aci,
            q0,
            q1,
            self._prev_u_rate,
            p.u_basal,
            p.isf_0,
            kinetics(p),
            self._plan,
        )
        return float(min(48.0, max(0.0, self._plan[0])) / (5.0 * p.isf_0))


import math
import numpy as np
from numba import njit


@njit
def _nadir_delayed(x0, q0, q1, d0, b_true, isf, s, ti, tm, kin, horizon):
    x = x0.copy()
    inv_5f = 1.0 / (5.0 * isf)
    nadir = 600.0
    for k in range(horizon):
        if k == 0:
            u = q0
        elif k == 1:
            u = q1
        elif k == 2:
            u = d0 * inv_5f
        else:
            u = max(0.0, d0 - 6.0 * (k - 2)) * inv_5f
        x = physio_step_rk2(
            x, u, b_true, 5.0, s,
            ti, kin[1], kin[2], tm,
            kin[4], kin[5], kin[6], kin[7], 1,
        )
        if k >= 3 and x[3] < nadir:
            nadir = x[3]
    return nadir


@njit
def _infuse_r1_mpc(x, si, b_mult, ti_mult, tm_mult, cov, spread, aci, q0, q1, prev_u, b_nom, isf, kin, old_plan):
    # Online parameter-adaptive multi-block receding-horizon MPC over the exact 2-step delayed plant.
    lengths = np.array([1, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6, 8, 9], dtype=np.int64)
    nb = len(lengths)
    H = 48
    ends = np.empty(nb, dtype=np.int64)
    blocks = np.empty(H, dtype=np.int64)
    c = 0
    for j in range(nb):
        for _ in range(lengths[j]):
            blocks[c] = j
            c += 1
        ends[j] = c

    f5 = 5.0 * isf
    inv_f5 = 1.0 / f5
    prev_d = prev_u * f5
    b_true = b_nom * b_mult
    d_base = b_true * f5
    ti = min(84.0, max(30.0, kin[0] * ti_mult))
    tm = min(66.0, max(18.0, kin[3] * tm_mult))
    s = isf * si

    plan = np.empty(nb, dtype=np.float64)
    for j in range(nb):
        L = lengths[j]
        nxt = old_plan[j + 1] if j + 1 < nb else d_base
        plan[j] = ((L - 1.0) * old_plan[j] + nxt) / L

    gp_sd = math.sqrt(max(0.0, cov[3, 3]))
    si_sd = math.sqrt(max(0.0, cov[7, 7]))
    bm_sd = math.sqrt(max(0.0, cov[8, 8]))
    ti_sd = math.sqrt(max(0.0, cov[9, 9]))
    gut = x[5] + x[6]
    gut_sd = math.sqrt(max(0.0, cov[5, 5] + 2.0 * cov[5, 6] + cov[6, 6]))

    x_nom = x.copy()
    x_adv = x.copy()
    x_adv[3] = max(25.0, x_adv[3] - 0.85 * gp_sd)
    if gut > 1e-6:
        fac = max(0.0, 1.0 - min(0.68, 0.60 * gut_sd / gut))
        x_adv[5] *= fac
        x_adv[6] *= fac
    si_adv = min(1.65, si * 1.15 + 0.09 + 0.68 * si_sd)
    bt_adv = b_nom * max(0.65, b_mult - 0.04 - 0.55 * bm_sd)

    for k in range(2):
        u_c = q0 if k == 0 else q1
        x_nom = physio_step_rk2(x_nom, u_c, b_true, 5.0, s, ti, kin[1], kin[2], tm, kin[4], kin[5], kin[6], kin[7], 1)
        x_adv = physio_step_rk2(x_adv, u_c, bt_adv, 5.0, isf * si_adv, ti, kin[1], kin[2], tm, kin[4], kin[5], kin[6], kin[7], 1)

    # Current-parameter unit-impulse response with inferred ti
    imp = np.empty(H, dtype=np.float64)
    z = np.zeros(7, dtype=np.float64)
    z[3] = kin[5]
    z[4] = kin[5]
    for k in range(H):
        u_imp = inv_f5 if k == 0 else 0.0
        z = physio_step_rk2(z, u_imp, 0.0, 5.0, isf, ti, kin[1], kin[2], tm, kin[4], kin[5], kin[6], kin[7], 1)
        imp[k] = kin[5] - z[3]

    R = np.zeros((nb, H), dtype=np.float64)
    st = 0
    for j in range(nb):
        ed = ends[j]
        for i in range(st, ed):
            for k in range(i, H):
                R[j, k] += imp[k - i]
        st = ed

    pred = np.empty(H, dtype=np.float64)
    low = np.empty(H, dtype=np.float64)
    g_nom = np.empty(H, dtype=np.float64)
    g_adv = np.empty(H, dtype=np.float64)
    wt = np.empty(H, dtype=np.float64)
    phi_norm = (kin[5] + 120.0) / kin[5]
    peak_pred = 0.0
    for k in range(H):
        u = plan[blocks[k]] * inv_f5
        x_nom = physio_step_rk2(x_nom, u, b_true, 5.0, s, ti, kin[1], kin[2], tm, kin[4], kin[5], kin[6], kin[7], 1)
        x_adv = physio_step_rk2(x_adv, u, bt_adv, 5.0, isf * si_adv, ti, kin[1], kin[2], tm, kin[4], kin[5], kin[6], kin[7], 1)
        pred[k] = x_nom[3]
        low[k] = x_adv[3]
        if pred[k] > peak_pred:
            peak_pred = pred[k]
        gn = max(55.0, pred[k])
        ga = max(55.0, low[k])
        g_nom[k] = si * (gn / (gn + 120.0)) * phi_norm
        g_adv[k] = si_adv * (ga / (ga + 120.0)) * phi_norm
        wt[k] = (0.984 ** k) * (1.0 + 1.85 * max(0.0, (pred[k] - 122.0) / 50.0))

    R_nom = R * g_nom
    R_adv = R * g_adv

    meal_load = gut * tm
    activity = min(1.0, max(0.0, (meal_load - 20.0) / 75.0))
    fresh = min(1.0, max(0.0, (x[5] / max(gut, 1e-8) - 0.25) / 0.55))
    meal_act = activity * (0.45 + 0.55 * fresh)
    hyper_act = min(1.0, max(0.0, (peak_pred - 145.0) / 55.0))
    drive = max(meal_act, 0.70 * hyper_act)

    target = 108.0 + min(5.5, 0.07 * spread) - 4.5 * meal_act
    low_lim = 99.5 + min(7.5, 0.16 * spread)
    prot = 6.5
    smooth = 740.0 * (1.0 - 0.62 * drive)
    track = 1.0
    max_fall = 1.85
    max_rise = 2.05 + 2.35 * drive

    diag_base = np.empty(nb, dtype=np.float64)
    for j in range(nb):
        acc = 0.0
        for k in range(H):
            rjk = R_nom[j, k]
            acc += wt[k] * rjk * rjk
        diag_base[j] = acc

    for sw in range(28):
        for turn in range(nb):
            j = turn if (sw % 2 == 0) else (nb - 1 - turn)
            left = plan[j - 1] if j > 0 else prev_d
            right = plan[j + 1] if j + 1 < nb else plan[j]
            old = plan[j]
            s_in = smooth * (1.0 - 0.35 * drive) if j == 0 else smooth
            s_out = smooth if j + 1 < nb else 0.0
            grad_j = s_in * (old - left) + s_out * (old - right) + track * (old - d_base)
            diag_j = s_in + s_out + track + diag_base[j]
            st_k = 0 if j == 0 else ends[j - 1]
            for k in range(st_k, H):
                rjk = R_nom[j, k]
                grad_j -= wt[k] * rjk * (pred[k] - target)
                if low[k] < low_lim:
                    rl = R_adv[j, k]
                    grad_j += prot * wt[k] * rl * (low_lim - low[k])
                    diag_j += prot * wt[k] * rl * rl
            lo_b = max(0.0, prev_d - max_fall) if j == 0 else 0.0
            hi_b = min(48.0, prev_d + max_rise) if j == 0 else 48.0
            nxt = min(hi_b, max(lo_b, old - grad_j / diag_j))
            mv = nxt - old
            if mv != 0.0:
                plan[j] = nxt
                for k in range(st_k, H):
                    pred[k] -= mv * R_nom[j, k]
                    low[k] -= mv * R_adv[j, k]

    # Multi-corner delayed-recovery safety barrier (56-step horizon covers slow tau_i tail)
    d0 = plan[0]
    if d0 > 1e-4:
        x_safe = x.copy()
        x_safe[3] = max(25.0, x_safe[3] - 1.15 * gp_sd)
        if gut > 1e-6:
            fac = max(0.0, 1.0 - min(0.75, 0.88 * gut_sd / gut))
            x_safe[5] *= fac
            x_safe[6] *= fac
        si_hi = min(1.65, si * 1.24 + 0.17 + 0.88 * si_sd)
        bt_lo = b_nom * max(0.65, b_mult - 0.048 - 0.68 * bm_sd)
        ti_lo = max(30.0, kin[0] * max(0.65, ti_mult - 1.00 * ti_sd))
        ti_hi = min(84.0, kin[0] * min(1.45, ti_mult + 1.00 * ti_sd))
        floor = 91.2 + min(16.0, 0.23 * spread + 0.54 * aci)

        w_nad = min(
            _nadir_delayed(x_safe, q0, q1, d0, bt_lo, isf, isf * si_hi, ti, tm, kin, 56),
            min(
                _nadir_delayed(x_safe, q0, q1, d0, bt_lo, isf, isf * si_hi, ti_lo, tm, kin, 56),
                _nadir_delayed(x_safe, q0, q1, d0, bt_lo, isf, isf * si_hi, ti_hi, tm, kin, 56),
            ),
        )
        if w_nad < floor:
            # Prefer slew-respecting cut unless genuine hypo threat (w_soft < floor - 4.5)
            soft_lo = max(0.0, prev_d - 3.2)
            w_soft = min(
                _nadir_delayed(x_safe, q0, q1, soft_lo, bt_lo, isf, isf * si_hi, ti, tm, kin, 56),
                min(
                    _nadir_delayed(x_safe, q0, q1, soft_lo, bt_lo, isf, isf * si_hi, ti_lo, tm, kin, 56),
                    _nadir_delayed(x_safe, q0, q1, soft_lo, bt_lo, isf, isf * si_hi, ti_hi, tm, kin, 56),
                ),
            )
            if w_soft >= floor - 4.5 and soft_lo < d0:
                lo_s, hi_s = soft_lo, d0
                if w_soft <= floor:
                    plan[0] = soft_lo
                    return plan
            else:
                w0 = min(
                    _nadir_delayed(x_safe, q0, q1, 0.0, bt_lo, isf, isf * si_hi, ti, tm, kin, 56),
                    min(
                        _nadir_delayed(x_safe, q0, q1, 0.0, bt_lo, isf, isf * si_hi, ti_lo, tm, kin, 56),
                        _nadir_delayed(x_safe, q0, q1, 0.0, bt_lo, isf, isf * si_hi, ti_hi, tm, kin, 56),
                    ),
                )
                if w0 <= floor:
                    plan[0] = 0.0
                    return plan
                lo_s, hi_s = 0.0, d0
            for _ in range(8):
                mid_s = 0.5 * (lo_s + hi_s)
                wm = min(
                    _nadir_delayed(x_safe, q0, q1, mid_s, bt_lo, isf, isf * si_hi, ti, tm, kin, 56),
                    min(
                        _nadir_delayed(x_safe, q0, q1, mid_s, bt_lo, isf, isf * si_hi, ti_lo, tm, kin, 56),
                        _nadir_delayed(x_safe, q0, q1, mid_s, bt_lo, isf, isf * si_hi, ti_hi, tm, kin, 56),
                    ),
                )
                if wm >= floor:
                    lo_s = mid_s
                else:
                    hi_s = mid_s
            plan[0] = lo_s
    return plan

    def step(self, cgm, prev_u_rate, dt, announced_carbs_g, step_idx):
        p = self.p
        kin = kinetics(p)
        b_nom = p.u_basal
        if step_idx == 0:
            self._q0 = b_nom
            self._q1 = b_nom
            # 13 states: 0:I1, 1:I2, 2:X, 3:Gp, 4:Gint, 5:D1, 6:D2,
            #            7:si, 8:b_mult, 9:ti_mult, 10:tm_mult, 11:e_ar, 12:bias
            self._M = np.zeros((1, 13), dtype=np.float64)
            self._M[0, 3] = 125.0
            self._M[0, 4] = 125.0
            self._M[0, 7] = 1.0
            self._M[0, 8] = 1.0
            self._M[0, 9] = 1.0
            self._M[0, 10] = 1.0
            self._V = np.zeros((1, 13, 13), dtype=np.float64)
            self._V[0, 7, 7] = 0.028
            self._V[0, 8, 8] = 0.032
            self._V[0, 9, 9] = 0.032
            self._V[0, 10, 10] = 0.030
            self._V[0, 11, 11] = 10.0
            self._W = np.ones(1, dtype=np.float64)
            # Labels: [last_meal_tick, bias_state (0=off,1=plateau,2=ramp_recov), bias_start_tick]
            self._L = np.array([[-99, 0, -99]], dtype=np.int64)
            self._noise_sd = 3.1
            self._rho_hat = 0.56
            self._c0 = 9.0
            self._c1 = -2.0
            self._last_cgm = np.nan
            self._last_d1 = np.nan
            self._gap = 0
            self._aci = 2.5
            self._hist = []
            if np.isfinite(cgm):
                self._M, self._V, self._W, self._L = _filter_r1(
                    self._M, self._V, self._W, self._L,
                    b_nom, b_nom, p.isf_0, kin,
                    cgm, self._noise_sd, self._rho_hat,
                    announced_carbs_g * p.k_carb, 0, 0,
                )
            elif announced_carbs_g > 0.0:
                self._M, self._V, self._W, self._L = _filter_r1(
                    self._M, self._V, self._W, self._L,
                    b_nom, b_nom, p.isf_0, kin,
                    cgm, self._noise_sd, self._rho_hat,
                    announced_carbs_g * p.k_carb, 0, 0,
                )
        else:
            u_app = self._q0
            self._q0, self._q1 = self._q1, prev_u_rate
            if self._hist:
                for entry in self._hist:
                    entry[0] = physio_step_rk2(
                        entry[0], u_app, entry[1], dt, entry[2],
                        entry[3], kin[1], kin[2], entry[4],
                        kin[4], kin[5], kin[6], kin[7], 1,
                    )
            self._M, self._V, self._W, self._L = _filter_r1(
                self._M, self._V, self._W, self._L,
                u_app, b_nom, p.isf_0, kin,
                cgm, self._noise_sd, self._rho_hat,
                announced_carbs_g * p.k_carb, step_idx, self._gap,
            )
            if np.isfinite(cgm) and np.isfinite(self._last_cgm):
                d1 = cgm - self._last_cgm
                if np.isfinite(self._last_d1) and abs(d1) < 12.0 and abs(self._last_d1) < 12.0:
                    d2 = d1 - self._last_d1
                    if abs(d2) < 14.0:
                        # For stationary AR(1) noise e_t = rho*e_{t-1} + eps:
                        # Var(d2) = sd^2 * (6 - 8*rho + 2*rho^2)
                        denom = max(1.2, math.sqrt(6.0 - 8.0 * self._rho_hat + 2.0 * self._rho_hat * self._rho_hat))
                        est_sd = min(5.4, max(2.0, abs(d2) * 1.253 / denom))
                        self._noise_sd += 0.030 * (est_sd - self._noise_sd)
                        # Track autocovariance of clean first differences when glucose slope is gentle
                        if abs(self.x[6]) < 0.35 and abs(self.x[2]) * p.isf_0 < 0.35:
                            self._c0 = 0.96 * self._c0 + 0.04 * (d1 * d1)
                            self._c1 = 0.96 * self._c1 + 0.04 * (d1 * self._last_d1)
                            if self._c0 > 2.0:
                                # Cov(d1_t, d1_{t-1}) / Var(d1) = -(1 - rho)/2 -> rho = 1 + 2*c1/c0
                                est_rho = min(0.76, max(0.35, 1.0 + 2.0 * (self._c1 / self._c0)))
                                self._rho_hat += 0.04 * (est_rho - self._rho_hat)
                self._last_d1 = d1
            else:
                self._last_d1 = np.nan
        self._gap = 0 if np.isfinite(cgm) else self._gap + 1
        self._last_cgm = cgm

        mean = self._W @ self._M
        self.x = mean[:7].copy()
        self.si_hat = float(mean[7])
        self.b_mult_hat = float(mean[8])
        self.ti_mult_hat = float(mean[9])
        self.tm_mult_hat = float(mean[10])
        diff = self._M - mean
        cov = np.einsum("i,ij,ik->jk", self._W, diff, diff) + np.einsum("i,ijk->jk", self._W, self._V)
        self.post_cov = cov
        self.P = cov[:7, :7].copy()
        self.si_var = float(cov[7, 7])
        self.pipe = (self._q0, self._q1)

        valid = bool(np.isfinite(cgm) and abs(mean[12]) < 3.5)
        if self._hist:
            for entry in self._hist:
                entry[5] &= valid
        if len(self._hist) == 6:
            old_x, _, _, _, _, ok = self._hist.pop(0)
            if ok and cgm < 175.0:
                miss = 1.0 if (old_x[4] - cgm > self._aci) else 0.0
                self._aci = min(14.0, max(1.0, self._aci + 0.65 * (miss - 0.10)))
        self._hist.append([
            self.x.copy(),
            b_nom * self.b_mult_hat,
            p.isf_0 * self.si_hat,
            kin[0] * self.ti_mult_hat,
            kin[3] * self.tm_mult_hat,
            valid,
        ])

        h, q, spread = _predict_r1(
            self._M, self._V, self._W,
            self._q0, self._q1, b_nom, p.isf_0, kin, self._aci,
        )
        self.spread = float(spread)
        return (
            float(np.clip(self.x[3], 15.0, 600.0)),
            float(np.clip(h, 15.0, 600.0)),
            float(np.clip(q, 15.0, 600.0)),
        )


import math
from numba import njit


@njit
def _step_phys(m, u_app, b_nom, isf, kin, n_sub):
    ti = min(84.0, max(30.0, kin[0] * m[9]))
    tm = min(66.0, max(18.0, kin[3] * m[10]))
    bt = b_nom * m[8]
    s = isf * m[7]
    return physio_step_rk2(
        m[:7], u_app, bt, 5.0, s,
        ti, kin[1], kin[2], tm,
        kin[4], kin[5], kin[6], kin[7], n_sub,
    )


@njit
def _advance_13(m, u_app, b_nom, isf, kin, rho):
    y = _step_phys(m, u_app, b_nom, isf, kin, 5)
    out = m.copy()
    out[:7] = y
    out[7] = 1.0 + 0.997 * (m[7] - 1.0)
    out[8] = 1.0 + 0.9992 * (m[8] - 1.0)
    out[9] = m[9]
    out[10] = m[10]
    out[11] = rho * m[11]

    I1 = 0.5 * (m[0] + y[0])
    I2 = 0.5 * (m[1] + y[1])
    X = 0.5 * (m[2] + y[2])
    Gp = 0.5 * (m[3] + y[3])
    D1 = 0.5 * (m[5] + y[5])
    D2 = 0.5 * (m[6] + y[6])
    si = m[7]
    tim = m[9]
    tmm = m[10]

    ti = min(84.0, max(30.0, kin[0] * tim))
    tm = min(66.0, max(18.0, kin[3] * tmm))
    inv_ti = 1.0 / ti
    inv_tx = 1.0 / kin[1]
    inv_tg = 1.0 / kin[2]
    inv_tm = 1.0 / tm

    gp_c = Gp if Gp > 25.0 else 25.0
    phi = (gp_c / (gp_c + 120.0)) * (255.0 / 135.0)
    dphi = (255.0 / 135.0) * 120.0 / ((gp_c + 120.0) ** 2)
    if phi < 0.45:
        phi = 0.45
        dphi = 0.0
    elif phi > 1.40:
        phi = 1.40
        dphi = 0.0

    A = np.zeros((11, 11), dtype=np.float64)
    A[0, 0] = -inv_ti
    A[0, 8] = -b_nom
    A[0, 9] = I1 * inv_ti / tim
    A[1, 0] = inv_ti
    A[1, 1] = -inv_ti
    A[1, 9] = -(I1 - I2) * inv_ti / tim
    A[2, 1] = inv_ti * inv_tx
    A[2, 2] = -inv_tx
    A[2, 9] = -I2 * inv_ti * inv_tx / tim
    A[3, 2] = -isf * si * phi
    A[3, 3] = -kin[4] - isf * si * dphi * X
    if Gp > kin[7]:
        A[3, 3] -= kin[6]
    A[3, 6] = 1.0
    A[3, 7] = -isf * phi * X
    A[4, 3] = inv_tg
    A[4, 4] = -inv_tg
    A[5, 5] = -inv_tm
    A[5, 10] = D1 * inv_tm / tmm
    A[6, 5] = inv_tm
    A[6, 6] = -inv_tm
    A[6, 10] = -(D1 - D2) * inv_tm / tmm

    S1 = np.eye(11) + A + 0.5 * (A @ A)
    S2 = S1 @ S1
    F11 = S2 @ S2 @ S1
    F11[7, 7] = 0.997
    F11[8, 8] = 0.9992
    return out, F11


@njit
def _filter_r1(M, V, W, L, u_app, b_nom, isf, kin, y, noise_sd, rho, ann_load, tick, gap):
    n_comp = len(W)
    obs = np.isfinite(y)
    cap = max(32, 24 * n_comp)
    cM = np.empty((cap, 13), dtype=np.float64)
    cV = np.empty((cap, 13, 13), dtype=np.float64)
    cW = np.empty(cap, dtype=np.float64)
    cL = np.empty((cap, 3), dtype=np.int64)
    cnt = 0
    g_fac = float(gap + 1)

    for i in range(n_comp):
        base_m = M[i]
        base_v = V[i]
        lw_i = math.log(W[i] + 1e-300)
        last_meal = L[i, 0]
        b_st = L[i, 1]  # 0=clean, 1=plateau, 2=ramp_recov
        b_start = L[i, 2]

        n_dyn = 1
        if tick > 0:
            if abs(base_m[2]) * isf > 0.14:
                n_dyn = 3
            else:
                n_dyn = 2

        for dmode in range(n_dyn):
            # Do not hallucinate a new unannounced meal while a negative compression offset is active/rebounding
            if tick > 0 and dmode == 1 and b_st > 0 and base_m[12] < -10.0:
                continue
            m = base_m.copy()
            v = base_v.copy()
            meal_tick = last_meal
            lp = lw_i
            if tick > 0:
                allow_meal = (tick - last_meal >= 5) and not (b_st > 0 and base_m[12] < -10.0)
                if dmode == 1:
                    if not allow_meal:
                        continue
                    tm_cur = min(66.0, max(18.0, kin[3] * m[10]))
                    imp = 92.0 / tm_cur
                    m[5] += imp
                    v[5, 5] += (66.0 / tm_cur) ** 2
                    meal_tick = tick
                    p_meal = 0.020 if (tick - last_meal >= 10) else 0.007
                    lp += math.log(p_meal)
                elif dmode == 2:
                    v[7, 7] += 0.25 ** 2
                    v[8, 8] += 0.065 ** 2
                    v[7, 8] -= 0.009
                    v[8, 7] -= 0.009
                    lp += math.log(0.011)
                else:
                    p_meal = (0.020 if (tick - last_meal >= 10) else 0.007) if allow_meal else 0.0
                    p_jump = 0.011 if (n_dyn == 3) else 0.0
                    lp += math.log(max(0.5, 1.0 - p_meal - p_jump))

                m, F11 = _advance_13(m, u_app, b_nom, isf, kin, rho)
                v11 = np.ascontiguousarray(v[:11, :11])
                v11_r = np.ascontiguousarray(v[:11, 11])
                v11_b = np.ascontiguousarray(v[:11, 12])
                V11 = F11 @ v11 @ F11.T
                V11_r = (F11 @ v11_r) * rho
                V11_b = F11 @ v11_b
                v_new = np.zeros((13, 13), dtype=np.float64)
                v_new[:11, :11] = V11
                v_new[:11, 11] = V11_r
                v_new[11, :11] = V11_r
                v_new[:11, 12] = V11_b
                v_new[12, :11] = V11_b
                v_new[11, 11] = rho * rho * v[11, 11] + (noise_sd ** 2) * (1.0 - rho * rho)
                v_new[11, 12] = rho * v[11, 12]
                v_new[12, 11] = v_new[11, 12]
                v_new[12, 12] = v[12, 12]
                v_new[3, 3] += 0.050
                v_new[4, 4] += 0.016
                v_new[5, 5] += (0.22 / kin[3]) ** 2
                v_new[7, 7] += 0.00018
                v_new[8, 8] += 0.000045
                v_new[9, 9] += 0.000004
                v_new[10, 10] += 0.000004
                v = v_new

            if not obs:
                n_sm = 1
            elif b_st == 2:
                n_sm = 3  # continue ramp, finish -> clean, or single-tick glitch
            elif b_st == 1:
                n_sm = 4  # persist plateau, snap off, start ramp recovery, or single-tick glitch
            else:
                n_sm = 3  # clean, start offset, or single-tick glitch

            raw_res = (y - m[4] - m[11] - m[12]) if obs else 0.0

            for sm in range(n_sm):
                if obs and b_st == 0 and sm > 0 and abs(raw_res) < 8.5:
                    continue
                if obs and b_st == 1:
                    age_b = tick - b_start
                    if sm == 0 and age_b > 20:
                        continue
                    if sm == 2:
                        # Symmetric gradual ramp recovery for both positive and negative offsets
                        # when residual moves back toward zero
                        if abs(m[12]) <= 10.0 or (m[12] * raw_res >= -2.5 * abs(m[12])):
                            continue
                    if sm == 3 and (abs(raw_res) < 8.5 or age_b > 20):
                        continue
                if obs and b_st == 2:
                    ramp_age = tick - b_start
                    if sm == 0 and ramp_age >= 4:
                        continue
                    if sm == 2 and (abs(raw_res) < 8.5 or ramp_age >= 4):
                        continue
                cm = m.copy()
                cv = v.copy()
                s_lp = lp
                new_bst = b_st
                new_bstart = b_start
                r_extra = 0.45

                if obs:
                    if b_st == 0:
                        p_on = min(0.10, 0.0055 * g_fac)
                        p_gl = 0.0045
                        if sm == 0:
                            s_lp += math.log(max(0.5, 1.0 - p_on - p_gl))
                        elif sm == 1:
                            cv[:, 12] = 0.0
                            cv[12, :] = 0.0
                            cm[12] = math.copysign(36.0, raw_res)
                            cv[12, 12] = 15.0 ** 2
                            new_bst = 1
                            new_bstart = tick
                            s_lp += math.log(p_on)
                        else:
                            # Single-tick glitch
                            r_extra = 28.0 ** 2
                            s_lp += math.log(p_gl)
                    elif b_st == 1:
                        age_b = tick - b_start
                        if age_b < 14:
                            p_off = min(0.45, 0.11 * g_fac)
                            p_ramp = 0.22 if (abs(cm[12]) > 10.0) else 0.0
                        elif age_b <= 17:
                            p_off = min(0.55, 0.30 * g_fac)
                            p_ramp = 0.26 if (abs(cm[12]) > 10.0) else 0.0
                        else:
                            p_off = min(0.75, 0.55 * g_fac)
                            p_ramp = 0.30 if (abs(cm[12]) > 10.0) else 0.0
                        p_gl = 0.005
                        if sm == 0:
                            # Persist plateau with aging hazard beyond contract ~16-call bound
                            cv[12, 12] += 0.25 ** 2
                            p_stay = max(0.03, 1.0 - p_off - p_ramp - p_gl)
                            s_lp += math.log(p_stay)
                            if age_b >= 18:
                                s_lp -= 0.6 * float(age_b - 17)
                        elif sm == 1:
                            # Snap off completely
                            cv[:, 12] = 0.0
                            cv[12, :] = 0.0
                            cm[12] = 0.0
                            new_bst = 0
                            new_bstart = -99
                            s_lp += math.log(p_off)
                        elif sm == 2:
                            # Start gradual ramp recovery (positive or negative offset releasing)
                            b_mag = abs(cm[12])
                            cm[12] *= 0.65
                            cv[:12, 12] *= 0.65
                            cv[12, :12] *= 0.65
                            ramp_sd = max(5.2, 0.16 * b_mag)
                            cv[12, 12] = 0.4225 * cv[12, 12] + ramp_sd * ramp_sd
                            new_bst = 2
                            new_bstart = tick
                            s_lp += math.log(max(0.05, p_ramp))
                        else:
                            # Single-tick glitch during active offset plateau
                            cv[12, 12] += 0.25 ** 2
                            r_extra = 28.0 ** 2
                            s_lp += math.log(p_gl)
                    else:
                        # b_st == 2: recovering ramp -> step closer to 0, finish at 0, or single-tick glitch
                        if sm == 0:
                            b_mag = abs(cm[12])
                            cm[12] *= 0.48
                            cv[:12, 12] *= 0.48
                            cv[12, :12] *= 0.48
                            ramp_sd = max(4.8, 0.18 * b_mag)
                            cv[12, 12] = 0.2304 * cv[12, 12] + ramp_sd * ramp_sd
                            new_bst = 2
                            s_lp += math.log(0.44)
                        elif sm == 1:
                            cv[:, 12] = 0.0
                            cv[12, :] = 0.0
                            cm[12] = 0.0
                            new_bst = 0
                            new_bstart = -99
                            s_lp += math.log(0.555)
                        else:
                            # Single-tick glitch during gradual ramp recovery
                            b_mag = abs(cm[12])
                            cm[12] *= 0.48
                            cv[:12, 12] *= 0.48
                            cv[12, :12] *= 0.48
                            ramp_sd = max(4.8, 0.18 * b_mag)
                            cv[12, 12] = 0.2304 * cv[12, 12] + ramp_sd * ramp_sd
                            r_extra = 28.0 ** 2
                            new_bst = 2
                            s_lp += math.log(0.005)

                    ph = cv[:, 4] + cv[:, 11] + cv[:, 12]
                    S = ph[4] + ph[11] + ph[12] + r_extra
                    z = y - (cm[4] + cm[11] + cm[12])
                    clipped = (y <= 40.0 and z > 0.0) or (y >= 400.0 and z < 0.0)
                    if clipped:
                        s_lp -= 0.5 * math.log(S)
                    else:
                        s_lp -= 0.5 * (math.log(S) + z * z / S)
                        invS = 1.0 / S
                        for a in range(13):
                            cm[a] += ph[a] * z * invS
                            pa = ph[a] * invS
                            for b in range(13):
                                cv[a, b] -= pa * ph[b]

                for j in (5, 6):
                    if cm[j] < 0.0:
                        vj = cv[j, j]
                        if vj > 1e-10:
                            delta = -cm[j]
                            if delta > 0.3 * math.sqrt(vj):
                                col = cv[:, j].copy()
                                inv_vj = 1.0 / vj
                                for a in range(13):
                                    cm[a] += col[a] * delta * inv_vj
                                    ca = 0.60 * col[a] * inv_vj
                                    for b in range(13):
                                        cv[a, b] -= ca * col[b]
                                s_lp -= min(6.0, 0.30 * delta * delta * inv_vj)
                        cm[j] = 0.0

                cm[3] = min(600.0, max(15.0, cm[3]))
                cm[4] = min(600.0, max(15.0, cm[4]))
                cm[7] = min(1.65, max(0.55, cm[7]))
                cm[8] = min(1.42, max(0.65, cm[8]))
                cm[9] = min(1.45, max(0.65, cm[9]))
                cm[10] = min(1.42, max(0.68, cm[10]))

                if new_bst == 1 and b_st == 1 and obs and cm[12] * m[12] <= 0.0:
                    s_lp -= 6.0
                if new_bst == 1 and obs and abs(cm[12]) < 8.0:
                    s_lp -= 0.7 * (8.0 - abs(cm[12])) / 8.0
                if new_bst == 2 and (abs(cm[12]) < 4.5 or (obs and cm[12] * m[12] <= 0.0)):
                    cm[12] = 0.0
                    cv[:, 12] = 0.0
                    cv[12, :] = 0.0
                    new_bst = 0
                    new_bstart = -99

                if ann_load > 0.0:
                    tm_cur = min(66.0, max(18.0, kin[3] * cm[10]))
                    # Branch A: On-time meal starts NOW
                    mA = cm.copy()
                    vA = cv.copy()
                    imp_mean = 0.90 * ann_load / tm_cur
                    imp_sd = 0.34 * ann_load / tm_cur
                    mA[5] += imp_mean
                    vA[5, 5] += imp_sd * imp_sd
                    d_imp_dtm = -imp_mean / cm[10]
                    vA[5, 10] += d_imp_dtm * vA[10, 10]
                    vA[10, 5] = vA[5, 10]
                    if cnt < cap:
                        cM[cnt] = mA
                        cV[cnt] = vA
                        cW[cnt] = s_lp + math.log(0.55)
                        cL[cnt, 0] = tick
                        cL[cnt, 1] = new_bst
                        cL[cnt, 2] = new_bstart
                        cnt += 1

                    # Branch B: Late announcement (meal ALREADY entered 1..4 ticks ago)
                    mB = cm.copy()
                    vB = cv.copy()
                    already_in = (tick - meal_tick <= 6) or ((cm[5] + cm[6]) * tm_cur > 28.0)
                    if not already_in:
                        dt_late = 10.0
                        e_lat = math.exp(-dt_late / tm_cur)
                        f1 = e_lat
                        f2 = (dt_late / tm_cur) * e_lat
                        load_est = 0.88 * ann_load / tm_cur
                        mB[5] += load_est * f1
                        mB[6] += load_est * f2
                        sd1 = 0.36 * ann_load * f1 / tm_cur
                        sd2 = 0.36 * ann_load * f2 / tm_cur
                        vB[5, 5] += sd1 * sd1
                        vB[6, 6] += sd2 * sd2
                        vB[5, 6] += sd1 * sd2
                        vB[6, 5] += sd1 * sd2
                    if cnt < cap:
                        cM[cnt] = mB
                        cV[cnt] = vB
                        cW[cnt] = s_lp + math.log(0.45)
                        cL[cnt, 0] = meal_tick if already_in else max(0, tick - 2)
                        cL[cnt, 1] = new_bst
                        cL[cnt, 2] = new_bstart
                        cnt += 1
                else:
                    if cnt < cap:
                        cM[cnt] = cm
                        cV[cnt] = cv
                        cW[cnt] = s_lp
                        cL[cnt, 0] = meal_tick
                        cL[cnt, 1] = new_bst
                        cL[cnt, 2] = new_bstart
                        cnt += 1

    limit = 20
    order = np.argsort(-cW[:cnt])
    top = cW[order[0]]
    kM = np.empty((limit, 13), dtype=np.float64)
    kV = np.empty((limit, 13, 13), dtype=np.float64)
    kW = np.zeros(limit, dtype=np.float64)
    kL = np.empty((limit, 3), dtype=np.int64)
    used = 0
    for idx in order:
        if cW[idx] < top - 12.0:
            break
        w = math.exp(cW[idx] - top)
        cm = cM[idx]
        cv = cV[idx]
        cl = cL[idx]
        match = -1
        for j in range(used):
            if cl[1] != kL[j, 1]:
                continue
            om = kM[j]
            if (
                abs(cm[3] - om[3]) < 3.0
                and abs(cm[12] - om[12]) < 3.5
                and abs(cm[5] - om[5]) * kin[3] < 16.0
                and abs(cm[6] - om[6]) * kin[3] < 14.0
                and abs(cm[7] - om[7]) < 0.08
                and abs(cm[8] - om[8]) < 0.07
            ):
                match = j
                break
        if match >= 0:
            j = match
            frac = w / (kW[j] + w)
            d = cm - kM[j]
            kM[j] += frac * d
            kV[j] = (1.0 - frac) * kV[j] + frac * cv + frac * (1.0 - frac) * np.outer(d, d)
            kW[j] += w
        elif used < limit:
            kM[used] = cm
            kV[used] = cv
            kW[used] = w
            kL[used] = cl
            used += 1

    kW[:used] /= kW[:used].sum()
    return kM[:used], kV[:used], kW[:used], kL[:used]


@njit
def _branch_delayed(m, q0, q1, u_br, b_nom, isf, kin, steps):
    x = m[:7].copy()
    ti = min(84.0, max(30.0, kin[0] * m[9]))
    tm = min(66.0, max(18.0, kin[3] * m[10]))
    bt = b_nom * m[8]
    s = isf * m[7]
    for step in range(steps):
        if step == 0:
            u_app = q0
        elif step == 1:
            u_app = q1
        else:
            u_app = u_br
        x = physio_step_rk2(
            x, u_app, bt, 5.0, s,
            ti, kin[1], kin[2], tm,
            kin[4], kin[5], kin[6], kin[7], 1,
        )
    return x[3]


@njit
def _predict_r1(M, V, W, q0, q1, b_nom, isf, kin, aci):
    n = len(W)
    mean = np.zeros(13, dtype=np.float64)
    for i in range(n):
        mean += W[i] * M[i]

    center_q = _branch_delayed(mean, q0, q1, 0.0, b_nom, isf, kin, 24)
    grad = np.zeros(13, dtype=np.float64)
    idxs = np.array([0, 1, 2, 3, 5, 6, 7, 8, 9, 10], dtype=np.int64)
    epss = np.array([0.02, 0.02, 0.001, 0.2, 0.01, 0.01, 0.02, 0.02, 0.02, 0.02], dtype=np.float64)
    for k in range(len(idxs)):
        j = idxs[k]
        ep = epss[k]
        dm = mean.copy()
        dm[j] += ep
        grad[j] = (_branch_delayed(dm, q0, q1, 0.0, b_nom, isf, kin, 24) - center_q) / ep

    h = 0.0
    ends = np.empty(n, dtype=np.float64)
    sds = np.empty(n, dtype=np.float64)
    for i in range(n):
        h += W[i] * _branch_delayed(M[i], q0, q1, b_nom, b_nom, isf, kin, 12)
        ends[i] = _branch_delayed(M[i], q0, q1, 0.0, b_nom, isf, kin, 24)
        var_i = 0.0
        for a in range(11):
            ga = grad[a]
            if ga != 0.0:
                for b in range(11):
                    var_i += ga * V[i, a, b] * grad[b]
        sds[i] = math.sqrt(max(1.0, 0.76 * var_i) + (0.48 * aci) ** 2 + 2.0)

    lo, hi = 15.0, 600.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        cdf = 0.0
        for i in range(n):
            cdf += W[i] * 0.5 * math.erfc((ends[i] - mid) / (1.41421356 * sds[i]))
        if cdf < 0.10:
            lo = mid
        else:
            hi = mid
    q10 = 0.5 * (lo + hi)
    q_mean = 0.0
    for i in range(n):
        q_mean += W[i] * ends[i]
    return h, q10, max(0.0, q_mean - q10)

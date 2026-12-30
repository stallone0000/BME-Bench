        if not hasattr(self, '_L_post'):
            self._L_post = 0.0
            self._U_post = 0.0
            self._prev_r_gap = None

        eng = x["eng"]
        q_noise = x["q_noise"]
        pairs = x["pairs"]
        count = int(x["count"])
        bank_state_box = x["bank_state_box"]

        init_beats = np.zeros((count, 5), dtype=np.float64)
        Lp, Up, prev_r = self._L_post, self._U_post, None
        for k, (p0, p1) in enumerate(pairs):
            _, c0, a0, q0 = p0
            _, c1, a1, q1 = p1
            r_k, s_k, d_k, g_k, Lp, Up = _invert_single_beat_init(
                c0, c1, a0, a1, Lp, Up, self._prev_r_gap if k == 0 else None, prev_r
            )
            p_k = float(np.clip((q0 * a0 + q1 * a1) / max(a0 * a0 + a1 * a1, 0.1), -1.0, 1.0))
            init_beats[k] = (r_k, s_k, d_k, g_k, p_k)
            prev_r = r_k

        sol0 = _JointSolverR2(eng, count, init_beats, [], self._L_post, self._U_post, self._prev_r_gap)
        th0 = sol0.solve_toeplitz_warm(sol0.initial, max_iter=5)
        B0 = th0[:5 * count].reshape(count, 5)
        c0, c1, a0, a1, _, _, _ = _forward_mechanics(B0[:, 0], B0[:, 1], B0[:, 2], B0[:, 3], self._L_post, self._U_post, self._prev_r_gap)
        echoes = eng.detect_dual_echoes(c0, c1, a0, a1, eng.cleaned - sol0.predict(th0))

        sol1 = _JointSolverR2(eng, count, B0, echoes, self._L_post, self._U_post, self._prev_r_gap)
        th1 = sol1.solve_toeplitz_warm(sol1.initial, max_iter=2)
        th1 = sol1.solve(th1, max_iter=1)

        pred1 = sol1.predict(th1)
        eng.repair_from_residual(pred1)
        r_noise2 = q_noise.with_radar_extra((eng.cleaned - pred1).astype(np.float64), low_band_only=False)
        eng.set_noise(r_noise2)
        dr1 = th1[5 * count + 3 * len(echoes):]
        eng.set_static_templates(eng.eval_static(0.5, dr1))
        eng.update_signal(eng.cleaned)

        B1 = th1[:5 * count].reshape(count, 5)
        c0, c1, a0, a1, _, _, _ = _forward_mechanics(B1[:, 0], B1[:, 1], B1[:, 2], B1[:, 3], self._L_post, self._U_post, self._prev_r_gap)
        th_prim = th1.copy()
        for m in range(len(echoes)):
            th_prim[5 * count + 3 * m + 1] = 0.0
        echoes2 = eng.detect_dual_echoes(c0, c1, a0, a1, eng.cleaned - sol1.predict(th_prim))

        sol2 = _JointSolverR2(eng, count, B1, echoes2, self._L_post, self._U_post, self._prev_r_gap)
        th2 = sol2.initial.copy()
        th2[5 * count + 3 * len(echoes2):] = dr1
        th2 = sol2.solve_toeplitz_warm(th2, max_iter=2)
        th2 = sol2.solve(th2, max_iter=3)

        # Refit ambiguous beats when residual energy or active constraints suggest a missed primary.
        if eng.size > 200:
            pred2_chk = sol2.predict(th2)
            rw_res = eng._spec_w(eng.radar - pred2_chk)
            mf_res = np.roll(
                _sfft.irfft(np.sum(eng.templates.conj() * rw_res[None, :, :], axis=1), n=eng.length, axis=-1),
                -eng.offset, axis=-1
            )[:, :eng.size].astype(np.float64)
            sc0_res, a0_res, _ = eng._profile_int(mf_res, 0, 75, eng.size - 75)

            Bf_chk = th2[:5 * count].reshape(count, 5)
            c0_chk, _, _, _, _, _, _ = _forward_mechanics(
                Bf_chk[:, 0], Bf_chk[:, 1], Bf_chk[:, 2], Bf_chk[:, 3], self._L_post, self._U_post, self._prev_r_gap
            )
            slammed = (
                (np.abs(Bf_chk[:, 1]) > 0.965)
                | (np.abs(Bf_chk[:, 2]) > 0.965)
                | (Bf_chk[:, 3] < 0.845)
                | (Bf_chk[:, 3] > 1.225)
            )
            cand_moves = []
            sc_work = sc0_res.copy()
            for _ in range(3):
                ix_p = int(np.argmax(sc_work))
                if float(sc_work[ix_p]) <= 360.0:
                    break
                sc_work[max(0, ix_p - 40):min(len(sc_work), ix_p + 41)] = -1.0
                if float(a0_res[ix_p]) <= 0.35:
                    continue
                c_unexp = float(75 + ix_p)
                after = np.nonzero((c0_chk - c_unexp >= 20.0) & (c0_chk - c_unexp <= 78.0))[0]
                k_near = int(after[0]) if len(after) else int(np.argmin(np.abs(c0_chk - c_unexp)))
                if all(cm != (k_near, c_unexp) for cm in cand_moves):
                    cand_moves.append((k_near, c_unexp))
                if k_near > 0 and abs(c0_chk[k_near - 1] - c_unexp) < 78.0:
                    cand_moves.append((k_near - 1, c_unexp))
            for k in np.nonzero(slammed)[0]:
                if all(cm[0] != int(k) for cm in cand_moves):
                    cand_moves.append((int(k), None))

            if cand_moves:
                moved = False
                for k, c0_hint in cand_moves:
                    Bk_cur = th2[:5 * count].reshape(count, 5)
                    c0_cur, _, _, _, _, _, _ = _forward_mechanics(
                        Bk_cur[:, 0], Bk_cur[:, 1], Bk_cur[:, 2], Bk_cur[:, 3], self._L_post, self._U_post, self._prev_r_gap
                    )
                    lo0 = max(78.0, (c0_cur[k - 1] + 82.0) if k > 0 else 78.0)
                    hi0 = min(eng.size - 82.0, (c0_cur[k + 1] - 82.0) if k < count - 1 else (eng.size - 82.0))
                    if hi0 <= lo0 + 1.0:
                        continue
                    th_no_k = th2.copy()
                    th_no_k[5 * k + 3] = 0.0
                    rw_k = eng._spec_w(eng.radar - sol2.predict(th_no_k))
                    mf_k = np.roll(
                        _sfft.irfft(np.sum(eng.templates.conj() * rw_k[None, :, :], axis=1), n=eng.length, axis=-1),
                        -eng.offset, axis=-1
                    )[:, :eng.size].astype(np.float64)
                    if c0_hint is not None and lo0 <= c0_hint <= hi0:
                        c0_targets = [c0_hint]
                    else:
                        grid0 = np.arange(lo0, hi0 + 0.01, 0.5)
                        sc0_g, _, _ = eng._profile(mf_k, 0, grid0)
                        ix1 = int(np.argmax(sc0_g))
                        c0_targets = [float(grid0[ix1])]
                        far = np.abs(grid0 - c0_targets[0]) >= 28.0
                        if np.any(far):
                            ix2 = int(np.argmax(np.where(far, sc0_g, -1.0)))
                            if sc0_g[ix2] > 320.0:
                                c0_targets.append(float(grid0[ix2]))
                    for c0_t in c0_targets:
                        p0_new, _ = eng._pick(mf_k, 0, np.arange(max(1.0, c0_t - 2.0), min(eng.size - 45.0, c0_t + 2.01), 0.25))
                        c0n = p0_new[1]
                        lo1 = max(1.0, c0n + 38.0)
                        hi1 = min(eng.size - 2.0, c0n + 74.0)
                        if hi1 <= lo1 + 0.5:
                            continue
                        p1_new, _ = eng._pick(mf_k, 1, np.arange(lo1, hi1 + 0.01, 0.25))
                        if k == 0:
                            Lp_k, Up_k, pr_k, gap_k = self._L_post, self._U_post, None, self._prev_r_gap
                        else:
                            _, _, _, _, Lp_k, Up_k, _ = _forward_mechanics(
                                th2[:5 * k:5], th2[1:5 * k:5], th2[2:5 * k:5], th2[3:5 * k:5], self._L_post, self._U_post, self._prev_r_gap
                            )
                            pr_k, gap_k = float(th2[5 * (k - 1)]), None
                        rk, sk, dk, gk, _, _ = _invert_single_beat_init(p0_new[1], p1_new[1], p0_new[2], p1_new[2], Lp_k, Up_k, gap_k, pr_k)
                        pk = float(np.clip((p0_new[3] * p0_new[2] + p1_new[3] * p1_new[2]) / max(p0_new[2] ** 2 + p1_new[2] ** 2, 0.1), -1.0, 1.0))
                        if abs(rk - th2[5 * k]) < 1.5 and abs(dk - th2[5 * k + 2]) < 0.25 and abs(sk - th2[5 * k + 1]) < 0.35:
                            continue
                        B_try = th2[:5 * count].reshape(count, 5).copy()
                        if abs(c0n - c0_cur[k]) > 15.0:
                            p_nb = float(B_try[k - 1, 4]) if k > 0 else pk
                            B_try[k] = (c0n - 16.0, 0.0, 0.0, 1.0, p_nb)
                        else:
                            B_try[k] = (rk, sk, dk, gk, pk)
                        orig_cl = eng.cleaned
                        eval_sig = orig_cl.copy()
                        u_lo = max(0, int(min(c0_cur[k], c0n)) - 36)
                        u_hi = min(eng.size, int(max(c0_cur[k], c0n)) + 145)
                        eval_sig[:, u_lo:u_hi] = eng.radar[:, u_lo:u_hi]
                        eng.update_signal(eval_sig)
                        loss_old_fair = sol2._loss_and_gn(th2, need_gn=False)
                        sol_tmp = _JointSolverR2(eng, count, B_try, [], self._L_post, self._U_post, self._prev_r_gap)
                        th_tmp = sol_tmp.solve_toeplitz_warm(sol_tmp.initial, max_iter=5)
                        th_tmp[-6:] = th2[-6:]
                        Bt = th_tmp[:5 * count].reshape(count, 5)
                        c0t, c1t, a0t, a1t, _, _, _ = _forward_mechanics(
                            Bt[:, 0], Bt[:, 1], Bt[:, 2], Bt[:, 3], self._L_post, self._U_post, self._prev_r_gap
                        )
                        ech_try = eng.detect_dual_echoes(c0t, c1t, a0t, a1t, eval_sig - sol_tmp.predict(th_tmp))
                        sol_try = _JointSolverR2(eng, count, Bt, ech_try, self._L_post, self._U_post, self._prev_r_gap)
                        th_try = sol_try.initial.copy()
                        th_try[-6:] = th2[-6:]
                        th_try = sol_try.solve_toeplitz_warm(th_try, max_iter=4)
                        th_try = sol_try.solve(th_try, max_iter=3)
                        lc = sol_try._loss_and_gn(th_try, need_gn=False)
                        eng.update_signal(orig_cl)
                        if lc < loss_old_fair - 40.0:
                            th2 = th_try
                            sol2 = sol_try
                            echoes2 = ech_try
                            moved = True
                if moved:
                    eng.repair_from_residual(sol2.predict(th2), skip_if_same=False)
                    th2 = sol2.solve(th2, max_iter=2)

        Bf = th2[:5 * count].reshape(count, 5)
        beats = Bf[:, :3].copy()
        beats[:, 1:] = np.clip(beats[:, 1:], -1.0, 1.0)
        last_lim = eng.size - 125.0
        min_gap = 90.00001
        if last_lim >= min_gap * count:
            beats[0, 0] = np.clip(beats[0, 0], 90.0, 135.0)
            beats[-1, 0] = max(beats[-1, 0], eng.size - 160.0)
            lo = 90.0
            for i in range(count):
                hi = last_lim - min_gap * (count - i - 1)
                beats[i, 0] = np.clip(beats[i, 0], lo, hi)
                lo = beats[i, 0] + min_gap
        else:
            beats[:, 0] = np.clip(beats[:, 0], 0.0, max(float(eng.size) - 1.0, 0.0))

        if not np.isfinite(beats).all():
            beats = np.column_stack((
                np.linspace(0.0, max(float(eng.size) - 1.0, 0.0), count),
                np.zeros(count, dtype=np.float64),
                np.zeros(count, dtype=np.float64),
            ))

        _, _, _, _, self._L_post, self._U_post, _ = _forward_mechanics(
            beats[:, 0], beats[:, 1], beats[:, 2], Bf[:, 3], self._L_post, self._U_post, self._prev_r_gap
        )
        self._prev_r_gap = float(eng.size) - float(beats[-1, 0])

        drf = th2[5 * count + 3 * len(echoes2):]
        dt_end = drf[0] * _BANK_X + drf[1] * _BANK_Q
        dG_end = drf[2] * _BANK_X + drf[3] * _BANK_Q
        dp_end = drf[4] * _BANK_X + drf[5] * _BANK_Q
        bank_state_box[0] = (
            eng.G0 * np.exp(dG_end)[None, :],
            eng.tau0 + dt_end[None, :],
            eng.phi0 + dp_end[None, :],
        )
        # Condition the electrical report after updating the mechanical filter.
        # Retain the joint packet fit for the next epoch's initial state.
        _refine_intervals(beats, eng.size)
        return np.ascontiguousarray(beats, dtype=np.float64)


import numpy as np
from scipy.special import ndtr
from scipy import fft as _sfft, linalg as _slinalg
from .decoder import (
    _BANK_OF_RX,
    _BANK_Q,
    _BANK_X,
    _eval_drift_nodes,
    _lagrange3_weights,
)

_WX_RX = _BANK_X[_BANK_OF_RX]
_WQ_RX = _BANK_Q[_BANK_OF_RX]
_WX_RX32 = _WX_RX.astype(np.float32)
_WQ_RX32 = _WQ_RX.astype(np.float32)


def _forward_mechanics(r, s, d, g, L_prev_post, U_prev_post, prev_r_gap):
    n = len(r)
    L, U, rho, A, B = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    c0, c1, a0, a1 = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    Lp, Up, al, be, dr_arr = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    cur_Lp, cur_Up = float(L_prev_post), float(U_prev_post)
    for k in range(n):
        if k == 0 and prev_r_gap is None:
            dr, Lk, Uk, rh, alk, bek = 160.0, 0.0, 0.0, 0.0, 0.0, 0.0
        else:
            dr = (prev_r_gap + r[0]) if k == 0 else (r[k] - r[k - 1])
            dr_e = max(float(dr), 1.0)
            alk, bek = math.exp(-dr_e / 580.0), math.exp(-dr_e / 310.0)
            Lk, Uk = alk * cur_Lp, bek * cur_Up
            rh = float(np.clip((160.0 - dr) / 55.0, -1.5, 1.5))
        dr_arr[k], al[k], be[k], L[k], U[k], rho[k] = dr, alk, bek, Lk, Uk, rh
        sk, dk, gk = float(s[k]), float(d[k]), float(g[k])
        Ak = 0.56 * sk + 0.28 * Lk + 0.11 * Uk - 0.09 * sk * Lk + 0.06 * rh
        Bk = 0.60 * dk + 0.24 * Uk - 0.14 * Lk + 0.08 * dk * Uk - 0.11 * rh
        c0k = r[k] + 16.0 - 5.2 * sk + 2.4 * dk + 4.5 * Lk - 3.2 * Uk - 1.8 * rh + 1.2 * sk * Lk
        c1k = c0k + 55.0 + 12.5 * Bk - 5.2 * Ak + 1.8 * Ak * Bk
        a0k = gk * (1.0 + 0.35 * Ak + 0.06 * Ak * Ak)
        a1k = 0.70 * gk * (1.0 - 0.35 * Ak + 0.05 * Bk)
        A[k], B[k], c0[k], c1[k], a0[k], a1[k] = Ak, Bk, c0k, c1k, a0k, a1k
        cur_Lp = float(np.clip(Lk + 0.44 * sk + 0.09 * sk * Uk - 0.12 * (Lk ** 3), -8.0, 8.0))
        cur_Up = float(np.clip(Uk + 0.56 * dk - 0.10 * sk * Lk - 0.14 * (Uk ** 3), -8.0, 8.0))
        Lp[k], Up[k] = cur_Lp, cur_Up
    return c0, c1, a0, a1, cur_Lp, cur_Up, (L, U, rho, A, B, al, be, dr_arr, Lp, Up)


def _forward_mechanics_and_jac(r, s, d, g, L_prev_post, U_prev_post, prev_r_gap):
    c0, c1, a0, a1, Lp_end, Up_end, (L, U, rho, A, B, al, be, dr_arr, Lp, Up) = _forward_mechanics(
        r, s, d, g, L_prev_post, U_prev_post, prev_r_gap
    )
    n = len(r)
    W = 5 * n
    jc0, jc1, ja0, ja1 = np.zeros((n, W)), np.zeros((n, W)), np.zeros((n, W)), np.zeros((n, W))
    jLp_prev, jUp_prev = np.zeros(W), np.zeros(W)
    cur_Lp, cur_Up = float(L_prev_post), float(U_prev_post)
    for k in range(n):
        ir, is_, id_, ig = 5 * k, 5 * k + 1, 5 * k + 2, 5 * k + 3
        jL, jU, jrho = np.zeros(W), np.zeros(W), np.zeros(W)
        if not (k == 0 and prev_r_gap is None):
            jdr = np.zeros(W)
            jdr[ir] = 1.0
            if k > 0:
                jdr[5 * (k - 1)] = -1.0
            jL = al[k] * jLp_prev - (al[k] * cur_Lp / 580.0) * jdr
            jU = be[k] * jUp_prev - (be[k] * cur_Up / 310.0) * jdr
            if -1.5 < (160.0 - dr_arr[k]) / 55.0 < 1.5:
                jrho = (-1.0 / 55.0) * jdr
        Lk, Uk, Ak, Bk, sk, dk, gk = L[k], U[k], A[k], B[k], s[k], d[k], g[k]
        jA = (0.28 - 0.09 * sk) * jL + 0.11 * jU + 0.06 * jrho
        jA[is_] += 0.56 - 0.09 * Lk
        jB = -0.14 * jL + (0.24 + 0.08 * dk) * jU - 0.11 * jrho
        jB[id_] += 0.60 + 0.08 * Uk
        jc0_k = (4.5 + 1.2 * sk) * jL - 3.2 * jU - 1.8 * jrho
        jc0_k[ir] += 1.0
        jc0_k[is_] += -5.2 + 1.2 * Lk
        jc0_k[id_] += 2.4
        jc1_k = jc0_k + (12.5 + 1.8 * Ak) * jB + (-5.2 + 1.8 * Bk) * jA
        ja0_k = gk * (0.35 + 0.12 * Ak) * jA
        ja0_k[ig] += 1.0 + 0.35 * Ak + 0.06 * Ak * Ak
        ja1_k = 0.70 * gk * (-0.35 * jA + 0.05 * jB)
        ja1_k[ig] += 0.70 * (1.0 - 0.35 * Ak + 0.05 * Bk)
        jc0[k], jc1[k], ja0[k], ja1[k] = jc0_k, jc1_k, ja0_k, ja1_k
        jLp_next = (1.0 - 0.36 * Lk * Lk) * jL + 0.09 * sk * jU
        jLp_next[is_] += 0.44 + 0.09 * Uk
        jUp_next = (1.0 - 0.42 * Uk * Uk) * jU - 0.10 * sk * jL
        jUp_next[is_] -= 0.10 * Lk
        jUp_next[id_] += 0.56
        jLp_prev, jUp_prev, cur_Lp, cur_Up = jLp_next, jUp_next, Lp[k], Up[k]
    return c0, c1, a0, a1, Lp_end, Up_end, jc0, jc1, ja0, ja1


def _invert_single_beat_init(c0, c1, a0, a1, L_prev_post, U_prev_post, prev_r_gap, prev_r):
    r = c0 - 16.0
    s, d = 0.0, 0.0
    g = float(np.clip(0.5 * (a0 + a1 / 0.70), 0.75, 1.30))
    for _ in range(5):
        if prev_r_gap is None and prev_r is None:
            Lk, Uk, rh = 0.0, 0.0, 0.0
        else:
            dr = max((prev_r_gap + r) if prev_r is None else (r - prev_r), 70.0)
            Lk, Uk = math.exp(-dr / 580.0) * L_prev_post, math.exp(-dr / 310.0) * U_prev_post
            rh = float(np.clip((160.0 - dr) / 55.0, -1.5, 1.5))
        A, B = 0.0, 0.0
        ratio, dc = a0 / max(a1, 0.05), c1 - c0
        for _ in range(4):
            num = 1.0 + 0.35 * A + 0.06 * A * A
            den = 0.70 * (1.0 - 0.35 * A + 0.05 * B)
            f1 = num / max(den, 0.1) - ratio
            f2 = 55.0 + 12.5 * B - 5.2 * A + 1.8 * A * B - dc
            j11 = ((0.35 + 0.12 * A) * den + num * (0.70 * 0.35)) / max(den * den, 1e-4)
            j12 = -(num * (0.70 * 0.05)) / max(den * den, 1e-4)
            j21, j22 = -5.2 + 1.8 * B, 12.5 + 1.8 * A
            det = j11 * j22 - j12 * j21
            A = float(np.clip(A - (j22 * f1 - j12 * f2) / det, -1.5, 1.5))
            B = float(np.clip(B - (-j21 * f1 + j11 * f2) / det, -1.5, 1.5))
        s = float(np.clip((A - 0.28 * Lk - 0.11 * Uk - 0.06 * rh) / max(0.56 - 0.09 * Lk, 0.25), -1.0, 1.0))
        d = float(np.clip((B - 0.24 * Uk + 0.14 * Lk + 0.11 * rh) / max(0.60 + 0.08 * Uk, 0.25), -1.0, 1.0))
        r = c0 - 16.0 + 5.2 * s - 2.4 * d - 4.5 * Lk + 3.2 * Uk + 1.8 * rh - 1.2 * s * Lk
        g = float(np.clip(a0 / max(1.0 + 0.35 * A + 0.06 * A * A, 0.3), 0.78, 1.28))
    Lp_next = float(np.clip(Lk + 0.44 * s + 0.09 * s * Uk - 0.12 * (Lk ** 3), -8.0, 8.0))
    Up_next = float(np.clip(Uk + 0.56 * d - 0.10 * s * Lk - 0.14 * (Uk ** 3), -8.0, 8.0))
    return r, s, d, g, Lp_next, Up_next


def _add_pkt32(sig: np.ndarray, pkt: np.ndarray, center: float) -> None:
    n = sig.shape[1]
    j = int(math.floor(center))
    f = np.float32(center - j)
    w0 = np.float32(1.0) - f
    for idx, w in ((j, w0), (j + 1, f)):
        if w == 0.0:
            continue
        start = idx - 32
        s0 = max(0, start)
        s1 = min(n, start + 65)
        if s0 < s1:
            sig[:, s0:s1] += w * pkt[:, (s0 - start):(s1 - start)]


class _JointSolverR2:
    def __init__(self, engine, count: int, init_beats: np.ndarray, echoes, L_post: float, U_post: float, prev_r_gap):
        self.eng = engine
        self.count = count
        self.echo_beats = [e[0] for e in echoes]
        self.n_echo = len(echoes)
        self.L_prev, self.U_prev, self.prev_r_gap = float(L_post), float(U_post), prev_r_gap
        self.n_beat_p = 5 * count
        self.n_echo_p = 3 * self.n_echo
        self.n_kin = self.n_beat_p + self.n_echo_p
        self.width = self.n_kin + 6

        th = np.zeros(self.width, dtype=np.float64)
        th[:self.n_beat_p] = init_beats.ravel()
        for m, (_, dl, gm, pr) in enumerate(echoes):
            th[self.n_beat_p + 3 * m:self.n_beat_p + 3 * m + 3] = (dl, gm, pr)
        self.initial = th

        unit = np.eye(self.width)
        jr, js, jd, jg, jp = unit[:self.n_beat_p].reshape(count, 5, -1).transpose(1, 0, 2)
        cons = [
            (js, -1.0, 1.0, 0.017), (jd, -1.0, 1.0, 0.020), (jg, 0.85, 1.22, 0.009),
            (jp, -1.0, 1.0, 0.012),
        ]
        if count > 1:
            cons.append((np.diff(jp, axis=0), -0.29, 0.29, 0.018))
        if engine.size - 125.0 >= 90.0 + 108.0 * max(count - 1, 0):
            cons.extend([
                (jr[[0]], 90.0, 135.0, 0.08),
                (jr[[-1]], engine.size - 160.0, engine.size - 125.0, 0.08),
            ])
            if count > 1:
                cons.append((np.diff(jr, axis=0), 108.0, 235.0, 0.10))
        else:
            cons.append((jr, 0.0, max(float(engine.size) - 1.0, 1.0), 0.20))
        if self.n_echo:
            je = unit[self.n_beat_p:self.n_kin].reshape(self.n_echo, 3, -1)
            cons.extend([(je[:, 0], 40.0, 68.0, 0.15), (je[:, 1], 0.38, 0.72, 0.015), (je[:, 2], -1.0, 1.0, 0.020)])
        jdr = unit[self.n_kin:]
        cons.extend([
            (jdr[[0]], -0.80, 0.80, 0.025), (jdr[[1]], -0.60, 0.60, 0.025),
            (jdr[[2]], -0.22, 0.22, 0.012), (jdr[[3]], -0.18, 0.18, 0.012),
            (jdr[[4]], -0.50, 0.50, 0.020), (jdr[[5]], -0.38, 0.38, 0.020),
        ])
        self.C_mat = np.concatenate([rows / sc for rows, _, _, sc in cons])
        self.c_lo = np.concatenate([np.full(len(rows), lo / sc) for rows, lo, _, sc in cons])
        self.c_hi = np.concatenate([np.full(len(rows), hi / sc) for rows, _, hi, sc in cons])

    def _unpack_packets(self, theta: np.ndarray, need_jac: bool = False):
        B = theta[:self.n_beat_p].reshape(self.count, 5)
        r, s, d, g, p = B[:, 0], B[:, 1], B[:, 2], B[:, 3], B[:, 4]
        dr_par = theta[self.n_kin:]
        if need_jac:
            c0, c1, a0, a1, Lp, Up, jc0, jc1, ja0, ja1 = _forward_mechanics_and_jac(r, s, d, g, self.L_prev, self.U_prev, self.prev_r_gap)
        else:
            c0, c1, a0, a1, Lp, Up, _ = _forward_mechanics(r, s, d, g, self.L_prev, self.U_prev, self.prev_r_gap)

        n_pkts = 2 * self.count + 2 * self.n_echo
        vibs = np.empty(n_pkts, dtype=np.int64)
        centers = np.empty(n_pkts, dtype=np.float64)
        amps = np.empty(n_pkts, dtype=np.float64)
        orients = np.empty(n_pkts, dtype=np.float64)
        vibs[:2 * self.count:2] = 0
        vibs[1:2 * self.count:2] = 1
        centers[:2 * self.count:2] = c0
        centers[1:2 * self.count:2] = c1
        amps[:2 * self.count:2] = a0
        amps[1:2 * self.count:2] = a1
        orients[:2 * self.count:2] = p
        orients[1:2 * self.count:2] = p
        for m, bk in enumerate(self.echo_beats):
            dl, gm, pr = theta[self.n_beat_p + 3 * m:self.n_beat_p + 3 * m + 3]
            idx = 2 * self.count + 2 * m
            vibs[idx], centers[idx], amps[idx], orients[idx] = 0, c0[bk] + dl, gm * a0[bk], pr
            vibs[idx + 1], centers[idx + 1], amps[idx + 1], orients[idx + 1] = 1, c1[bk] + dl, gm * a1[bk], pr

        if not need_jac:
            return vibs, centers, amps, orients, dr_par, Lp, Up

        Jc = np.zeros((n_pkts, self.n_kin), dtype=np.float64)
        Ja = np.zeros((n_pkts, self.n_kin), dtype=np.float64)
        Jp = np.zeros((n_pkts, self.n_kin), dtype=np.float64)
        Jc[:2 * self.count:2, :self.n_beat_p] = jc0
        Jc[1:2 * self.count:2, :self.n_beat_p] = jc1
        Ja[:2 * self.count:2, :self.n_beat_p] = ja0
        Ja[1:2 * self.count:2, :self.n_beat_p] = ja1
        for k in range(self.count):
            Jp[2 * k, 5 * k + 4] = 1.0
            Jp[2 * k + 1, 5 * k + 4] = 1.0
        for m, bk in enumerate(self.echo_beats):
            dl, gm, pr = theta[self.n_beat_p + 3 * m:self.n_beat_p + 3 * m + 3]
            eb = self.n_beat_p + 3 * m
            idx = 2 * self.count + 2 * m
            Jc[idx, :self.n_beat_p] = jc0[bk]; Jc[idx, eb] = 1.0
            Ja[idx, :self.n_beat_p] = gm * ja0[bk]; Ja[idx, eb + 1] = a0[bk]
            Jp[idx, eb + 2] = 1.0
            Jc[idx + 1, :self.n_beat_p] = jc1[bk]; Jc[idx + 1, eb] = 1.0
            Ja[idx + 1, :self.n_beat_p] = gm * ja1[bk]; Ja[idx + 1, eb + 1] = a1[bk]
            Jp[idx + 1, eb + 2] = 1.0
        return vibs, centers, amps, orients, dr_par, Lp, Up, Jc, Ja, Jp

    def solve_toeplitz_warm(self, init: np.ndarray, max_iter: int = 6) -> np.ndarray:
        th = init.copy()
        eng = self.eng
        n_kin = self.n_kin
        C_k = self.C_mat[:-6, :n_kin]
        lo_k = self.c_lo[:-6]
        hi_k = self.c_hi[:-6]

        def eval_t(t_vec, need_j):
            if need_j:
                vibs, centers, amps, orients, _, _, _, Jc, Ja, Jp = self._unpack_packets(t_vec, need_jac=True)
            else:
                vibs, centers, amps, orients, _, _, _ = self._unpack_packets(t_vec, need_jac=False)
            idx = np.floor(centers).astype(int)
            f = centers - idx
            rows = (idx[:, None] + np.array([0, 0, 1, 1])[None, :]).ravel()
            modes = (2 * vibs[:, None] + np.array([0, 1, 0, 1])[None, :]).ravel()
            vals = np.column_stack((amps, amps * orients))
            wts = np.column_stack(((1.0 - f)[:, None] * vals, f[:, None] * vals)).ravel()
            lag = (rows[:, None] - rows[None, :]) % eng.length
            G_pkt = eng.gram[modes[:, None], modes[None, :], lag]
            stat = eng.match[modes, rows % eng.length]
            diff = G_pkt @ wts - stat
            cv = C_k @ t_vec[:n_kin]
            exc = cv - np.clip(cv, lo_k, hi_k)
            loss = float(wts @ (diff - stat) + exc @ exc)
            if not need_j:
                return loss
            jval = np.stack((Ja, orients[:, None] * Ja + amps[:, None] * Jp), axis=1)
            jsh = Jc[:, None, :] * vals[:, :, None]
            D = np.concatenate(((1.0 - f)[:, None, None] * jval - jsh, f[:, None, None] * jval + jsh), axis=1).reshape(-1, n_kin)
            grad = D.T @ diff + C_k.T @ exc
            H = D.T @ (G_pkt @ D)
            act = C_k[exc != 0.0]
            if len(act):
                H += act.T @ act
            return loss, grad, H

        step_lim = np.ones(n_kin, dtype=np.float64)
        step_lim[:self.n_beat_p:5] = 20.0
        if self.n_echo:
            step_lim[self.n_beat_p:self.n_kin:3] = 10.0

        for _ in range(max_iter):
            loss, grad, H = eval_t(th, True)
            H.flat[::n_kin + 1] += 0.15
            try:
                step = _slinalg.solve(H, -grad, assume_a="pos")
            except _slinalg.LinAlgError:
                break
            if not np.isfinite(step).all() or float(np.max(np.abs(step))) < 1e-3:
                break
            sc_tr = float(np.max(np.abs(step) / step_lim))
            if sc_tr > 1.0:
                step = step / sc_tr
            accepted = False
            for frac in (1.0, 0.5, 0.25, 0.125):
                cand = th.copy()
                cand[:n_kin] += frac * step
                cl = eval_t(cand, False)
                if math.isfinite(cl) and cl < loss:
                    th = cand
                    accepted = True
                    break
            if not accepted:
                break
        return th

    def _synth_packets(self, vibs, centers, amps, orients, dr_par, need_derivs=False, need_drift_waveforms=False):
        eng = self.eng
        N = eng.size
        u_all = np.clip(centers / N, 0.0, 1.0)
        W3 = _lagrange3_weights(u_all).astype(np.float32)
        u32 = u_all.astype(np.float32)
        a32 = amps.astype(np.float32)
        o32 = orients.astype(np.float32)
        pred = np.zeros((50, N), dtype=np.float32)

        if need_derivs:
            H3, dHt3, dHp3 = _eval_drift_nodes(eng.K_fft32, eng.G0, eng.tau0, eng.phi0, dr_par, need_derivs=True)
            n_pkts = len(vibs)
            H_pkts = np.empty((n_pkts, 2, 50, 65), dtype=np.float32)
            pt_dt_all = np.empty((n_pkts, 50, 65), dtype=np.float32)
            pt_dG_all = np.empty((n_pkts, 50, 65), dtype=np.float32)
            pt_dp_all = np.empty((n_pkts, 50, 65), dtype=np.float32)
            if need_drift_waveforms:
                base_dt = np.zeros((50, N), dtype=np.float32)
                base_dG = np.zeros((50, N), dtype=np.float32)
                base_dp = np.zeros((50, N), dtype=np.float32)
            for b in (0, 1):
                ix = np.nonzero(vibs == b)[0]
                if not len(ix):
                    continue
                wb = W3[ix]
                Hb = (wb @ H3[:, b].reshape(3, -1)).reshape(len(ix), 2, 50, 65)
                H_pkts[ix] = Hb
                ua = u32[ix] * a32[ix]
                w_or = np.hstack((wb * ua[:, None], wb * (ua * o32[ix])[:, None]))
                pt_dt = (w_or @ dHt3[:, b].transpose(1, 0, 2, 3).reshape(6, -1)).reshape(len(ix), 50, 65)
                pt_dp = (w_or @ dHp3[:, b].transpose(1, 0, 2, 3).reshape(6, -1)).reshape(len(ix), 50, 65)
                pkts = a32[ix, None, None] * (Hb[:, 0] + o32[ix, None, None] * Hb[:, 1])
                pt_dG = u32[ix, None, None] * pkts
                pt_dt_all[ix] = pt_dt
                pt_dG_all[ix] = pt_dG
                pt_dp_all[ix] = pt_dp
                for loc, m in enumerate(ix):
                    c = float(centers[m])
                    j = int(math.floor(c))
                    f = np.float32(c - j)
                    w0 = np.float32(1.0) - f
                    if 32 <= j and j + 34 <= N:
                        sl0, sl1 = slice(j - 32, j + 33), slice(j - 31, j + 34)
                        pred[:, sl0] += w0 * pkts[loc]; pred[:, sl1] += f * pkts[loc]
                        if need_drift_waveforms:
                            base_dt[:, sl0] += w0 * pt_dt[loc]; base_dt[:, sl1] += f * pt_dt[loc]
                            base_dG[:, sl0] += w0 * pt_dG[loc]; base_dG[:, sl1] += f * pt_dG[loc]
                            base_dp[:, sl0] += w0 * pt_dp[loc]; base_dp[:, sl1] += f * pt_dp[loc]
                    else:
                        _add_pkt32(pred, pkts[loc], c)
                        if need_drift_waveforms:
                            _add_pkt32(base_dt, pt_dt[loc], c)
                            _add_pkt32(base_dG, pt_dG[loc], c)
                            _add_pkt32(base_dp, pt_dp[loc], c)
            if need_drift_waveforms:
                dpred_dr = np.stack([
                    base_dt * _WX_RX32[:, None], base_dt * _WQ_RX32[:, None],
                    base_dG * _WX_RX32[:, None], base_dG * _WQ_RX32[:, None],
                    base_dp * _WX_RX32[:, None], base_dp * _WQ_RX32[:, None],
                ], axis=0)
            else:
                dpred_dr = None
            return pred, H_pkts, dpred_dr, (pt_dt_all, pt_dG_all, pt_dp_all)
        else:
            H3 = _eval_drift_nodes(eng.K_fft32, eng.G0, eng.tau0, eng.phi0, dr_par, need_derivs=False)
            for b in (0, 1):
                ix = np.nonzero(vibs == b)[0]
                if not len(ix):
                    continue
                wb = W3[ix]
                w_or = np.hstack((wb * a32[ix, None], wb * (a32[ix] * o32[ix])[:, None]))
                pkts = (w_or @ H3[:, b].transpose(1, 0, 2, 3).reshape(6, -1)).reshape(len(ix), 50, 65)
                for loc, m in enumerate(ix):
                    c = float(centers[m])
                    j = int(math.floor(c))
                    f = np.float32(c - j)
                    if 32 <= j and j + 34 <= N:
                        pred[:, j - 32:j + 33] += (np.float32(1.0) - f) * pkts[loc]
                        pred[:, j - 31:j + 34] += f * pkts[loc]
                    else:
                        _add_pkt32(pred, pkts[loc], c)
            return pred

    def predict(self, theta: np.ndarray) -> np.ndarray:
        vibs, centers, amps, orients, dr_par, _, _ = self._unpack_packets(theta, need_jac=False)
        return self._synth_packets(vibs, centers, amps, orients, dr_par, need_derivs=False)

    def _dot_kin(self, field_50N: np.ndarray, H_pkts: np.ndarray, centers: np.ndarray, amps: np.ndarray, orients: np.ndarray, Jc, Ja, Jp):
        N = self.eng.size
        n_pkts = len(centers)
        gc, ga, go = np.empty(n_pkts), np.empty(n_pkts), np.empty(n_pkts)
        for m in range(n_pkts):
            H0, H1 = H_pkts[m, 0], H_pkts[m, 1]
            c, a, o = float(centers[m]), float(amps[m]), float(orients[m])
            j = int(math.floor(c))
            f = c - j
            if 32 <= j and j + 34 <= N:
                sl0 = field_50N[:, j - 32:j + 33]
                sl1 = field_50N[:, j - 31:j + 34]
                d0_0 = float(np.vdot(sl0, H0))
                d0_1 = float(np.vdot(sl0, H1))
                d1_0 = float(np.vdot(sl1, H0))
                d1_1 = float(np.vdot(sl1, H1))
            else:
                d0_0 = d0_1 = d1_0 = d1_1 = 0.0
                for is_next, idx_c in ((False, j), (True, j + 1)):
                    s0, s1 = max(0, idx_c - 32), min(N, idx_c + 33)
                    if s0 < s1:
                        slp = field_50N[:, s0:s1]
                        slh = H_pkts[m, :, :, (s0 - (idx_c - 32)):(s1 - (idx_c - 32))]
                        v0, v1 = float(np.vdot(slp, slh[0])), float(np.vdot(slp, slh[1]))
                        if is_next:
                            d1_0, d1_1 = v0, v1
                        else:
                            d0_0, d0_1 = v0, v1
            df0 = (1.0 - f) * d0_0 + f * d1_0
            df1 = (1.0 - f) * d0_1 + f * d1_1
            ga[m] = df0 + o * df1
            go[m] = a * df1
            gc[m] = a * ((d1_0 - d0_0) + o * (d1_1 - d0_1))
        return Jc.T @ gc + Ja.T @ ga + Jp.T @ go

    def _loss_and_gn(self, theta: np.ndarray, need_gn: bool = True, refresh_drift_hess: bool = True, cached_dr_h=None):
        eng = self.eng
        need_wf = need_gn and (refresh_drift_hess or cached_dr_h is None)
        if need_gn:
            vibs, centers, amps, orients, dr_par, _, _, Jc, Ja, Jp = self._unpack_packets(theta, need_jac=True)
            pred, H_pkts, dpred_dr, dr_pkts = self._synth_packets(
                vibs, centers, amps, orients, dr_par, need_derivs=True, need_drift_waveforms=need_wf
            )
        else:
            vibs, centers, amps, orients, dr_par, _, _ = self._unpack_packets(theta, need_jac=False)
            pred = self._synth_packets(vibs, centers, amps, orients, dr_par, need_derivs=False)

        res_raw = eng.cleaned - pred
        c_val = self.C_mat @ theta
        exc = c_val - np.clip(c_val, self.c_lo, self.c_hi)
        if not need_gn:
            return eng._prec_and_loss(res_raw, need_prec=False) + 0.5 * float(exc @ exc)

        data_loss, res_p = eng._prec_and_loss(res_raw, need_prec=True)
        loss = data_loss + 0.5 * float(exc @ exc)

        grad = np.zeros(self.width, dtype=np.float64)
        grad[:self.n_kin] = -self._dot_kin(res_p, H_pkts, centers, amps, orients, Jc, Ja, Jp)
        if need_wf:
            grad[self.n_kin:] = -(dpred_dr.reshape(6, -1) @ res_p.ravel()).astype(np.float64)
        else:
            pt_dt_all, pt_dG_all, pt_dp_all = dr_pkts
            N = eng.size
            acc = np.zeros((3, 50), dtype=np.float64)
            for m in range(len(centers)):
                c = float(centers[m])
                j = int(math.floor(c))
                f = np.float32(c - j)
                if 32 <= j and j + 34 <= N:
                    bl = (np.float32(1.0) - f) * res_p[:, j - 32:j + 33] + f * res_p[:, j - 31:j + 34]
                    acc[0] += np.sum(bl * pt_dt_all[m], axis=1, dtype=np.float64)
                    acc[1] += np.sum(bl * pt_dG_all[m], axis=1, dtype=np.float64)
                    acc[2] += np.sum(bl * pt_dp_all[m], axis=1, dtype=np.float64)
                else:
                    for idx_c, wt in ((j, np.float32(1.0) - f), (j + 1, f)):
                        s0, s1 = max(0, idx_c - 32), min(N, idx_c + 33)
                        if s0 < s1:
                            slp = wt * res_p[:, s0:s1]
                            tsl = slice(s0 - (idx_c - 32), s1 - (idx_c - 32))
                            acc[0] += np.sum(slp * pt_dt_all[m, :, tsl], axis=1, dtype=np.float64)
                            acc[1] += np.sum(slp * pt_dG_all[m, :, tsl], axis=1, dtype=np.float64)
                            acc[2] += np.sum(slp * pt_dp_all[m, :, tsl], axis=1, dtype=np.float64)
            grad[self.n_kin + 0] = -float(acc[0] @ _WX_RX)
            grad[self.n_kin + 1] = -float(acc[0] @ _WQ_RX)
            grad[self.n_kin + 2] = -float(acc[1] @ _WX_RX)
            grad[self.n_kin + 3] = -float(acc[1] @ _WQ_RX)
            grad[self.n_kin + 4] = -float(acc[2] @ _WX_RX)
            grad[self.n_kin + 5] = -float(acc[2] @ _WQ_RX)
        grad += self.C_mat.T @ exc

        rows = (np.floor(centers).astype(int)[:, None] + np.array([0, 0, 1, 1])[None, :]).ravel()
        modes = (2 * vibs[:, None] + np.array([0, 1, 0, 1])[None, :]).ravel()
        f_arr = centers - np.floor(centers)
        vals = np.column_stack((amps, amps * orients))
        jval = np.stack((Ja, orients[:, None] * Ja + amps[:, None] * Jp), axis=1)
        jsh = Jc[:, None, :] * vals[:, :, None]
        D_kin = np.concatenate(((1.0 - f_arr)[:, None, None] * jval - jsh, f_arr[:, None, None] * jval + jsh), axis=1).reshape(-1, self.n_kin)
        lag = (rows[:, None] - rows[None, :]) % eng.length
        G_pkt = eng.gram[modes[:, None], modes[None, :], lag]
        H_mat = np.zeros((self.width, self.width), dtype=np.float64)
        H_mat[:self.n_kin, :self.n_kin] = D_kin.T @ (G_pkt @ D_kin)

        if refresh_drift_hess or cached_dr_h is None:
            pad_dr = np.zeros((6, 50, eng.length), dtype=np.float32)
            pad_dr[:, :, eng.offset:eng.offset + eng.size] = dpred_dr
            sp_dr = _sfft.rfft(pad_dr, axis=-1)
            sw_dr_raw = eng.whiten(sp_dr)
            flat_r = np.ascontiguousarray(sw_dr_raw * eng._sqrt_pw[None, None, :]).view(np.float32).reshape(6, -1)
            H_dd = (flat_r @ flat_r.T).astype(np.float64)
            cached_dr_h = H_dd
        else:
            H_dd = cached_dr_h

        H_mat[self.n_kin:, self.n_kin:] = H_dd
        act = self.C_mat[exc != 0.0]
        if len(act):
            H_mat += act.T @ act
        return loss, grad, H_mat, cached_dr_h

    def solve(self, init: np.ndarray, max_iter: int = 5, cached_dr=None):
        th = init.copy()
        lam = 0.20
        step_lim = np.ones(self.width, dtype=np.float64)
        step_lim[:self.n_beat_p:5] = 20.0
        if self.n_echo:
            step_lim[self.n_beat_p:self.n_kin:3] = 10.0
        for _ in range(max_iter):
            loss, grad, H, cached_dr = self._loss_and_gn(
                th, need_gn=True, refresh_drift_hess=(cached_dr is None), cached_dr_h=cached_dr
            )
            H_d = H.copy()
            H_d.flat[::self.width + 1] += lam
            try:
                step = _slinalg.solve(H_d, -grad, assume_a="pos")
            except _slinalg.LinAlgError:
                lam *= 4.0
                continue
            if not np.isfinite(step).all() or float(np.max(np.abs(step))) < 1e-3:
                break
            sc_tr = float(np.max(np.abs(step) / step_lim))
            if sc_tr > 1.0:
                step = step / sc_tr
            accepted = False
            for frac in (1.0, 0.5, 0.25):
                cand = th + frac * step
                cl = self._loss_and_gn(cand, need_gn=False)
                if math.isfinite(cl) and cl < loss:
                    th = cand
                    accepted = True
                    lam = max(0.05, lam * 0.6)
                    break
            if not accepted:
                lam = min(40.0, lam * 3.0)
                if lam >= 40.0:
                    break
        self._last_cached_dr = cached_dr
        return th


def _refine_intervals(beats, length):
    """Condition close pairs on the narrow phase of an alternating drive."""
    r = beats[:, 0]
    rr = np.diff(r)
    if len(rr) < 7:
        return
    parity = int(np.median(rr[1::2]) < np.median(rr[::2]))
    short = rr[parity::2]
    long = rr[1-parity::2]
    floor = 108.0 if np.median(short) < 135 else 158.0
    if np.median(long) < floor + 12 or np.median(np.abs(short - floor - .75)) > 2:
        return

    # Marginalize over a uniform short interval with a Gaussian timing error.
    # Pairs are disjoint. Preserve their midpoint and the original beat order.
    sigma = 0.8
    lo = (floor - short) / sigma
    hi = lo + 1.5 / sigma
    norm = ndtr(hi) - ndtr(lo)
    shift = sigma * (np.exp(-0.5*lo**2) - np.exp(-0.5*hi**2))
    shift /= np.sqrt(2*np.pi) * np.maximum(norm, 1e-12)
    shift = np.clip(shift, -2.0, 2.0)
    trial = r.copy()
    trial[parity:-1:2] -= 0.5 * shift
    trial[parity+1::2] += 0.5 * shift
    # A reflection lock can displace one endpoint by many samples.
    # Use same-parity shape consistency to identify the less reliable endpoint.
    for j in np.flatnonzero(np.abs(short - floor - .75) > 4.0):
        left = parity + 2*j
        indices = (left, left + 1)
        profile = np.array([np.median(beats[i % 2::2, 1:], axis=0) for i in indices])
        mismatch = np.linalg.norm(beats[left:left+2, 1:] - profile, axis=1)
        bad = int(np.argmax(mismatch))
        if mismatch[bad] < 0.5 or mismatch[bad] < 1.5 * mismatch[1-bad]:
            continue
        i = indices[bad]
        proposal = trial.copy()
        proposal[left + 1 - bad] = r[left + 1 - bad]
        proposal[i] = r[left + 1 - bad] + (2 * bad - 1) * (floor + .75)
        if np.min(np.diff(proposal)) >= 90.00001 and proposal[0] >= 0 and proposal[-1] < length:
            trial = proposal
            beats[i,1:] = profile[bad]
    if np.min(np.diff(trial)) >= 90.00001:
        r[:] = trial

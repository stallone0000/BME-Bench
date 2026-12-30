import numpy as np


class Optimisation:
    prescribed_gy = 10.

    def hard_radiation_criterion(self, dose_map, v95=0.95):
        #THIS IS NOT FULLY DIFFERENTIABLE! PLEAS ONLY USE FOR EVALUATION!
        pre_dose_95 = self.prescribed_gy * v95

        circle_dose_grey = np.ravel(dose_map[self.target_mask])
        sort_circle_dose_grey_index = np.argsort(-circle_dose_grey)
        sort_circle_dose_grey = circle_dose_grey[sort_circle_dose_grey_index]

        healthy_dose_grey = np.ravel(dose_map[~self.target_mask])

        # volume in % that has at least 95% of the prescribed dose. Target 100%
        V95_Tumor = np.sum((circle_dose_grey >= pre_dose_95)) * 100 / len(circle_dose_grey)

        # dose in gy that 95% of the volume has received at least. Target 10 Gy
        D95_Tumor = sort_circle_dose_grey[int(0.95 * len(sort_circle_dose_grey))]

        # maximum of dose received in %. Target: Not bigger than 107%
        D_max_Tumor = np.max(circle_dose_grey) * 100 / self.prescribed_gy

        # maximum of the dose received in gy. Target: As small as possible
        D_max_Healthy = np.max(healthy_dose_grey)

        return V95_Tumor, D95_Tumor, D_max_Tumor, D_max_Healthy

    def otimizing_weights(self, case, beams):
        """Return one shared schedule and pulse intensities."""
        import math
        from scipy.optimize import minimize
        gates = case["gates"]
        delay = case["delay"]
        dwell = case["dwell"]
        origin = case["origin"]
        loss = case["loss"]
        live = case["live"]
        stage = case["stage"]
        lab = case["lab"]
        N, G = gates.shape
        R = delay.shape[1]
        S = live.shape[0]
        GR = G * R
        K = N * GR
        t_mask = lab == 0
        d_mask = lab == 1
        e_mask = lab == 2
        Mt = int(np.sum(t_mask))
        Md = int(np.sum(d_mask))
        has_multi = len(np.unique(stage)) > 1

        # 1. Full-K continuous warmstart
        L0_k = np.repeat((live * (stage == 0)[None, :]).astype(np.float64), GR, axis=1)
        L1_k = np.repeat((live * (stage <= 1)[None, :]).astype(np.float64), GR, axis=1)
        L2_k = np.repeat(live.astype(np.float64), GR, axis=1)
        bt = beams[:, :, t_mask]
        bd = beams[:, :, d_mask]
        be = beams[:, :, e_mask]
        loss_k = np.tile(loss[:, None, :], (1, G, 1)).reshape(K)

        def fn_full(x):
            C2 = np.einsum("sk,skv->sv", L2_k * x[None, :], bt)
            B2 = np.einsum("sk,skv->sv", L2_k * x[None, :], bd)
            e2 = C2 - 10.0
            m2 = C2 - C2.mean(axis=0, keepdims=True)
            f = 2.5 * np.mean(e2 ** 2) + 30.0 * np.mean(m2 ** 2) + 0.035 * np.mean(B2 ** 2) + 0.015 * float(np.sum((loss_k * x) ** 2))
            g2 = (5.0 / (S * Mt)) * np.einsum("sv,skv->sk", e2, bt)
            gm = (60.0 / (S * Mt)) * np.einsum("sv,skv->sk", m2, bt)
            gd = (0.07 / (S * Md)) * np.einsum("sv,skv->sk", B2, bd)
            grad = ((g2 + gm + gd) * L2_k).sum(axis=0) + 0.03 * (loss_k ** 2) * x
            if has_multi:
                C0 = np.einsum("sk,skv->sv", L0_k * x[None, :], bt)
                C1 = np.einsum("sk,skv->sv", L1_k * x[None, :], bt)
                e0 = C0 - (10.0 / 3.0)
                e1 = C1 - (20.0 / 3.0)
                f += 2.5 * 0.5 * (np.mean(e0 ** 2) + np.mean(e1 ** 2))
                grad += ((2.5 / (S * Mt)) * np.einsum("sv,skv->sk", e0, bt) * L0_k + (2.5 / (S * Mt)) * np.einsum("sv,skv->sk", e1, bt) * L1_k).sum(axis=0)
            return float(f), grad

        res1 = minimize(fn_full, np.full(K, 0.5 / GR), jac=True, method="L-BFGS-B", bounds=[(0.0, 2.5)] * K, options={"maxiter": 140})
        x_mat = res1.x.reshape(N, GR)
        loc = np.argmax(x_mat, axis=1)
        ids = np.arange(N, dtype=np.int64) * GR + loc

        # Continuous refit on selected columns with exact path-heat hinge
        sel_t = bt[:, ids, :]
        sel_d = bd[:, ids, :]
        L0 = (live * (stage == 0)[None, :]).astype(np.float64)
        L1 = (live * (stage <= 1)[None, :]).astype(np.float64)
        L2 = live.astype(np.float64)
        g_s = loc // R
        r_s = loc % R
        ends0 = origin + gates[np.arange(N), g_s] + delay[np.arange(N), r_s] + dwell
        losses0 = loss[np.arange(N), r_s]
        M_paths = []
        for s in range(S):
            ps = np.where(live[s] == 1)[0]
            diff = ends0[ps, None] - ends0[ps][None, :]
            M = np.tril(np.exp(-np.maximum(diff, 0.0) / 28000.0)) * losses0[ps][None, :]
            M_paths.append((ps, M))

        def fn_refit(w_v):
            C2 = np.einsum("si,siv->sv", L2 * w_v[None, :], sel_t)
            B2 = np.einsum("si,siv->sv", L2 * w_v[None, :], sel_d)
            e2 = C2 - 10.0
            m2 = C2 - C2.mean(axis=0, keepdims=True)
            f = 2.5 * np.mean(e2 ** 2) + 30.0 * np.mean(m2 ** 2) + 0.035 * np.mean(B2 ** 2)
            g2 = (5.0 / (S * Mt)) * np.einsum("sv,siv->si", e2, sel_t)
            gm = (60.0 / (S * Mt)) * np.einsum("sv,siv->si", m2, sel_t)
            gd = (0.07 / (S * Md)) * np.einsum("sv,siv->si", B2, sel_d)
            grad = ((g2 + gm + gd) * L2).sum(axis=0)
            if has_multi:
                C0 = np.einsum("si,siv->sv", L0 * w_v[None, :], sel_t)
                C1 = np.einsum("si,siv->sv", L1 * w_v[None, :], sel_t)
                e0 = C0 - (10.0 / 3.0)
                e1 = C1 - (20.0 / 3.0)
                f += 2.5 * 0.5 * (np.mean(e0 ** 2) + np.mean(e1 ** 2))
                grad += ((2.5 / (S * Mt)) * np.einsum("sv,siv->si", e0, sel_t) * L0 + (2.5 / (S * Mt)) * np.einsum("sv,siv->si", e1, sel_t) * L1).sum(axis=0)
            for ps, M in M_paths:
                over = np.maximum(M @ w_v[ps] - 2.75, 0.0)
                if np.any(over > 0):
                    f += 4.0 * float(np.sum(over ** 2))
                    grad[ps] += 8.0 * (M.T @ over)
            return float(f), grad

        res2 = minimize(fn_refit, np.clip(x_mat.sum(axis=1), 0.0, 2.5), jac=True, method="L-BFGS-B", bounds=[(0.0, 2.5)] * N, options={"maxiter": 200})
        w = np.clip(np.round(res2.x * 8.0), 0, 20) / 8.0

        if not has_multi:
            return ids, w

        # 2. Vectorized exact discrete coordinate descent over (g, r, q)
        slot_scens = [np.where(live[:, i] == 1)[0] for i in range(N)]
        path_slots = [np.where(live[s] == 1)[0] for s in range(S)]
        g_idx = np.arange(GR) // R
        r_idx = np.arange(GR) % R
        all_ends = origin[:, None] + gates[:, g_idx] + delay[:, r_idx] + dwell[:, None]
        all_loss = loss[:, r_idx]

        L0 = (live * (stage == 0)[None, :]).astype(np.float64)
        L1 = (live * (stage <= 1)[None, :]).astype(np.float64)
        L2 = live.astype(np.float64)
        C0_t = np.einsum("si,siv->sv", L0 * w[None, :], bt[:, ids, :])
        C1_t = np.einsum("si,siv->sv", L1 * w[None, :], bt[:, ids, :])
        C2_t = np.einsum("si,siv->sv", L2 * w[None, :], bt[:, ids, :])
        C2_d = np.einsum("si,siv->sv", L2 * w[None, :], bd[:, ids, :])
        C2_e = np.einsum("si,siv->sv", L2 * w[None, :], be[:, ids, :])

        slot_pos = {(s, int(ii)): pos for s in range(S) for pos, ii in enumerate(path_slots[s])}

        def p_heats(cloc, cw):
            ends = all_ends[np.arange(N), cloc]
            losses = all_loss[np.arange(N), cloc]
            pm = np.zeros(S, dtype=np.float64)
            for s in range(S):
                H, u, mx = 0.0, 0.0, 0.0
                for ii in path_slots[s]:
                    e = ends[ii]
                    H = H * math.exp(-(e - u) / 28000.0) + losses[ii] * cw[ii]
                    u = e
                    if H > mx:
                        mx = H
                pm[s] = mx
            return pm

        def batch_heat(i, clocs, cws, cur_loc, cur_w, cur_pm):
            ends = all_ends[np.arange(N), cur_loc]
            losses = all_loss[np.arange(N), cur_loc]
            act = slot_scens[i]
            inact_m = np.ones(S, dtype=bool)
            inact_m[act] = False
            base = float(np.max(cur_pm[inact_m])) if np.any(inact_m) else 0.0
            out = np.full(len(clocs), base, dtype=np.float64)
            ec = all_ends[i, clocs]
            dc = all_loss[i, clocs] * cws
            for s in act:
                ps = path_slots[s]
                pos = slot_pos[(int(s), i)]
                H_p, u_p, mx_p = 0.0, 0.0, 0.0
                for pi in range(pos):
                    ii = ps[pi]
                    e = ends[ii]
                    H_p = H_p * math.exp(-(e - u_p) / 28000.0) + losses[ii] * cur_w[ii]
                    u_p = e
                    if H_p > mx_p:
                        mx_p = H_p
                Hv = H_p * np.exp(-(ec - u_p) / 28000.0) + dc
                mv = np.maximum(mx_p, Hv)
                uv = ec
                for pi in range(pos + 1, len(ps)):
                    ii = ps[pi]
                    en = ends[ii]
                    Hv = Hv * np.exp(-(en - uv) / 28000.0) + losses[ii] * cur_w[ii]
                    uv = en
                    mv = np.maximum(mv, Hv)
                out = np.maximum(out, mv)
            return out

        cur_pm = p_heats(loc, w)
        for _ in range(8):
            imp = 0
            for i in range(N):
                act = slot_scens[i]
                p_i = int(stage[i])
                old_id, old_loc, old_w = int(ids[i]), int(loc[i]), float(w[i])
                old_q = int(round(old_w * 8.0))
                k0 = i * GR
                if old_w > 0.0:
                    dt_o = old_w * bt[act, old_id]
                    dd_o = old_w * bd[act, old_id]
                    de_o = old_w * be[act, old_id]
                    C2_t[act] -= dt_o
                    C2_d[act] -= dd_o
                    C2_e[act] -= de_o
                    if p_i == 0:
                        C0_t[act] -= dt_o
                        C1_t[act] -= dt_o
                    elif p_i == 1:
                        C1_t[act] -= dt_o

                Bt = bt[act, k0:k0 + GR, :]
                Bd = bd[act, k0:k0 + GR, :]
                Be = be[act, k0:k0 + GR, :]
                num = np.einsum("sv,skv->k", 10.0 - C2_t[act], Bt)
                den = np.einsum("skv,skv->k", Bt, Bt) + 1e-12
                if p_i == 0:
                    num = num + 0.5 * np.einsum("sv,skv->k", (10.0 / 3.0) - C0_t[act], Bt) + 0.5 * np.einsum("sv,skv->k", (20.0 / 3.0) - C1_t[act], Bt)
                    den = den * 2.0
                elif p_i == 1:
                    num = num + 0.5 * np.einsum("sv,skv->k", (20.0 / 3.0) - C1_t[act], Bt)
                    den = den * 1.5
                q_est = np.clip(np.round((num / den) * 8.0).astype(np.int64), 0, 20)

                clocs, cqs = [], []
                for lc in range(GR):
                    qe = int(q_est[lc])
                    qs = {0, max(0, qe - 2), max(0, qe - 1), qe, min(20, qe + 1), min(20, qe + 2)}
                    if lc == old_loc:
                        qs.add(old_q)
                    for qv in sorted(qs):
                        clocs.append(lc)
                        cqs.append(qv)
                clocs = np.array(clocs, dtype=np.int64)
                cqs = np.array(cqs, dtype=np.int64)
                cws = cqs / 8.0

                hb = batch_heat(i, clocs, cws, loc, w, cur_pm)
                inact = np.setdiff1d(np.arange(S), act)
                it_sq = float(np.sum((C2_t[inact] - 10.0) ** 2)) if len(inact) else 0.0
                id_sq = float(np.sum(C2_d[inact] ** 2)) if len(inact) else 0.0
                i0_sq = float(np.sum((C0_t[inact] - 10.0 / 3.0) ** 2)) if len(inact) else 0.0
                i1_sq = float(np.sum((C1_t[inact] - 20.0 / 3.0) ** 2)) if len(inact) else 0.0
                imt = float(np.max(C2_t[inact])) if len(inact) else 0.0
                imd = float(np.max(C2_d[inact])) if len(inact) else 0.0
                ime = float(np.max(C2_e[inact])) if len(inact) else 0.0
                ist = np.sum(C2_t[inact], axis=0) if len(inact) else np.zeros(Mt)
                ist2 = np.sum(C2_t[inact] ** 2, axis=0) if len(inact) else np.zeros(Mt)

                dt = cws[:, None, None] * np.transpose(Bt[:, clocs, :], (1, 0, 2))
                dd = cws[:, None, None] * np.transpose(Bd[:, clocs, :], (1, 0, 2))
                de = cws[:, None, None] * np.transpose(Be[:, clocs, :], (1, 0, 2))
                c2t_a = C2_t[act][None, :, :] + dt
                c2d_a = C2_d[act][None, :, :] + dd
                c2e_a = C2_e[act][None, :, :] + de

                t_rms = np.sqrt((it_sq + np.sum((c2t_a - 10.0) ** 2, axis=(1, 2))) / (S * Mt))
                d_rms = np.sqrt((id_sq + np.sum(c2d_a ** 2, axis=(1, 2))) / (S * Md))
                st = ist[None, :] + np.sum(c2t_a, axis=1)
                st2 = ist2[None, :] + np.sum(c2t_a ** 2, axis=1)
                m_rms = np.sqrt(np.mean(np.maximum(st2 / S - (st / S) ** 2, 0.0), axis=1))
                if p_i == 0:
                    i_sq = i0_sq + np.sum((C0_t[act][None, :, :] + dt - 10.0 / 3.0) ** 2, axis=(1, 2)) + i1_sq + np.sum((C1_t[act][None, :, :] + dt - 20.0 / 3.0) ** 2, axis=(1, 2))
                elif p_i == 1:
                    i_sq = float(np.sum((C0_t - 10.0 / 3.0) ** 2)) + i1_sq + np.sum((C1_t[act][None, :, :] + dt - 20.0 / 3.0) ** 2, axis=(1, 2))
                else:
                    i_sq = np.full(len(clocs), float(np.sum((C0_t - 10.0 / 3.0) ** 2) + np.sum((C1_t - 20.0 / 3.0) ** 2)))
                i_rms = np.sqrt(i_sq / (2.0 * S * Mt))

                mxt = np.maximum(imt, np.max(c2t_a, axis=(1, 2)))
                mxd = np.maximum(imd, np.max(c2d_a, axis=(1, 2)))
                mxe = np.maximum(ime, np.max(c2e_a, axis=(1, 2)))

                rt, rm, rd, ri, rh = t_rms / 0.560, m_rms / 0.125, d_rms / 5.78, i_rms / 0.520, hb / 3.31
                rmx = np.maximum.reduce([rt, rm, rd, ri, rh])
                sc = rt**2 + rm**2 + rd**2 + ri**2 + rh**2 + 3.0 * (rmx**4)
                sc += 50.0 * np.maximum(mxt - 13.0, 0.0)**2 + 50.0 * np.maximum(mxd - 9.8, 0.0)**2 + 50.0 * np.maximum(mxe - 12.2, 0.0)**2

                bi = int(np.argmin(sc))
                nloc, nq = int(clocs[bi]), int(cqs[bi])
                nw = nq / 8.0
                nid = k0 + nloc
                ids[i], loc[i], w[i] = nid, nloc, nw
                if nw > 0.0:
                    dtn, ddn, den = nw * bt[act, nid], nw * bd[act, nid], nw * be[act, nid]
                    C2_t[act] += dtn
                    C2_d[act] += ddn
                    C2_e[act] += den
                    if p_i == 0:
                        C0_t[act] += dtn
                        C1_t[act] += dtn
                    elif p_i == 1:
                        C1_t[act] += dtn
                if nloc != old_loc or nq != old_q:
                    imp += 1
                    cur_pm = p_heats(loc, w)
            if imp == 0:
                break
        return ids, w

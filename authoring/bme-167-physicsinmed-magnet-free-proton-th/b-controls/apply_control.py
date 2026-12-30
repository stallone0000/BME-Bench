"""Install one of Role B's independent discrimination controls into /workspace."""
import sys
from pathlib import Path

WORKSPACE = Path("/workspace")


def replace_body(rel_path: str, body: str):
    p = WORKSPACE / rel_path
    raw = p.read_text()
    marker = "        raise NotImplementedError"
    idx = raw.rfind(marker)
    assert idx > 0, f"marker not found in {rel_path}"
    p.write_text(raw[:idx] + body.lstrip("\n"))


SVB_EXACT = """
        couch = np.asarray(case["couch"], dtype=float)
        gates = np.asarray(case["gates"], dtype=float)
        delay = np.asarray(case["delay"], dtype=float)
        ranges = np.asarray(case["ranges"], dtype=float)
        n, g_cnt = gates.shape
        r_cnt = ranges.shape[1]
        pts = []
        for i in range(n):
            x, y = float(couch[i, 0]), float(couch[i, 1])
            for g in range(g_cnt):
                tg = float(gates[i, g])
                for r in range(r_cnt):
                    pts.append(Point(x=x, y=y, z=float(ranges[i, r]), t=tg + float(delay[i, r]), section=i))
        return pts
"""

SIMUPT_EXACT = """
        hu = np.asarray(case["hu"], dtype=np.float64)
        vox = np.asarray(case["vox"], dtype=np.float64)
        dwell = np.asarray(case["dwell"], dtype=np.float64)
        clock = np.asarray(case["clock"], dtype=np.float64)
        traces = np.asarray(case["traces"], dtype=np.float64)
        S, N, L = traces.shape
        K = len(points)
        V = vox.shape[0]

        rsp = np.interp(hu + 1000.0, self.HU_to_RSP[:, 0], self.HU_to_RSP[:, 1])
        rsp_fix_cum = np.cumsum(rsp[:, :, :35], axis=2)
        fixed_total = rsp_fix_cum[:, :, 34]
        rsp_mob_cum = np.cumsum(rsp[:, :, 35:], axis=2)

        vx, vy = vox[:, 0], vox[:, 1]
        vz = vox[:, 2].astype(np.int64)
        ix = np.rint((vx + 40.0) / 2.0).astype(np.int64)
        iy = np.rint((vy + 30.0) / 2.0).astype(np.int64)
        is_mob = vz >= 35
        fix_idx = np.where(~is_mob)[0]
        mob_idx = np.where(is_mob)[0]

        vol = 0.5 * (rsp[ix, iy, vz] + rsp[ix, iy, vz + 1])

        coords = np.array([(*p.coords(), p.t, p.sections) for p in points], dtype=np.float64)
        sec = np.rint(coords[:, 4]).astype(np.int64)
        t0 = coords[:, 3]
        dw = dwell[sec]
        t_samp = np.stack([t0, t0 + 0.5 * dw, t0 + dw], axis=-1)

        dx_all = np.empty((S, K, 3), dtype=np.float64)
        for s in range(S):
            for i in range(N):
                m = (sec == i)
                if np.any(m):
                    dx_all[s, m, :] = np.interp(t_samp[m, :], clock, traces[s, i, :])

        beams = np.zeros((S, K, V), dtype=np.float64)
        x0 = coords[:, 0][:, None]
        y0 = coords[:, 1][:, None]
        z0 = (194.0 - coords[:, 2])[:, None]

        if len(fix_idx) > 0:
            self.mesh_x_mm_wed = np.broadcast_to(vx[fix_idx][None, :], (K, len(fix_idx)))
            self.mesh_y_mm_wed = np.broadcast_to(vy[fix_idx][None, :], (K, len(fix_idx)))
            w_fix = rsp_fix_cum[ix[fix_idx], iy[fix_idx], vz[fix_idx]]
            self.mesh_z_mm_wed = np.broadcast_to(w_fix[None, :], (K, len(fix_idx)))
            dose_fix = self.generate_beam(x0, y0, z0, 2000.0) * vol[fix_idx][None, :]
            beams[:, :, fix_idx] = dose_fix[None, :, :]

        if len(mob_idx) > 0:
            m_ix, m_iy = ix[mob_idx], iy[mob_idx]
            m_vx, m_vy = vx[mob_idx], vy[mob_idx]
            m_wed = rsp_mob_cum[m_ix, m_iy, vz[mob_idx] - 35]
            m_vol = vol[mob_idx]
            self.mesh_y_mm_wed = np.broadcast_to(m_vy[None, :], (K, len(mob_idx)))
            simpson_w = (1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0)
            for s in range(S):
                acc = np.zeros((K, len(mob_idx)), dtype=np.float64)
                for q, sw in enumerate(simpson_w):
                    X_q = dx_all[s, :, q][:, None] + m_vx[None, :]
                    u = np.clip((X_q + 40.0) / 2.0, 0.0, 40.0)
                    i0 = np.floor(u).astype(np.int64)
                    i1 = np.minimum(i0 + 1, 40)
                    fr = u - i0
                    w_ent = (1.0 - fr) * fixed_total[i0, m_iy[None, :]] + fr * fixed_total[i1, m_iy[None, :]]
                    self.mesh_x_mm_wed = X_q
                    self.mesh_z_mm_wed = w_ent + m_wed[None, :]
                    acc += sw * self.generate_beam(x0, y0, z0, 2000.0)
                beams[s][:, mob_idx] = acc * m_vol[None, :]

        return beams
"""

SIMUPT_BYPASS = """
        # Standalone bypass: loads beam.dat directly and never calls self.generate_beam or self.lookup_ID!
        from pathlib import Path
        tbl = np.loadtxt(Path(__file__).with_name("beam.dat"), dtype=np.float64)
        id_w, sig_w = tbl[:, 0], tbl[:, 1]
        knots = np.arange(len(id_w), dtype=np.float64)
        hu = np.asarray(case["hu"], dtype=np.float64)
        vox = np.asarray(case["vox"], dtype=np.float64)
        dwell = np.asarray(case["dwell"], dtype=np.float64)
        clock = np.asarray(case["clock"], dtype=np.float64)
        traces = np.asarray(case["traces"], dtype=np.float64)
        S, N, L = traces.shape
        K = len(points)
        V = vox.shape[0]
        rsp = np.interp(hu + 1000.0, self.HU_to_RSP[:, 0], self.HU_to_RSP[:, 1])
        rsp_fix_cum = np.cumsum(rsp[:, :, :35], axis=2)
        fixed_total = rsp_fix_cum[:, :, 34]
        rsp_mob_cum = np.cumsum(rsp[:, :, 35:], axis=2)
        vx, vy = vox[:, 0], vox[:, 1]
        vz = vox[:, 2].astype(np.int64)
        ix = np.rint((vx + 40.0) / 2.0).astype(np.int64)
        iy = np.rint((vy + 30.0) / 2.0).astype(np.int64)
        is_mob = vz >= 35
        fix_idx = np.where(~is_mob)[0]
        mob_idx = np.where(is_mob)[0]
        vol = 0.5 * (rsp[ix, iy, vz] + rsp[ix, iy, vz + 1])
        coords = np.array([(*p.coords(), p.t, p.sections) for p in points], dtype=np.float64)
        sec = np.rint(coords[:, 4]).astype(np.int64)
        t0 = coords[:, 3]
        dw = dwell[sec]
        t_samp = np.stack([t0, t0 + 0.5 * dw, t0 + dw], axis=-1)
        dx_all = np.empty((S, K, 3), dtype=np.float64)
        for s in range(S):
            for i in range(N):
                m = (sec == i)
                if np.any(m):
                    dx_all[s, m, :] = np.interp(t_samp[m, :], clock, traces[s, i, :])
        beams = np.zeros((S, K, V), dtype=np.float64)
        x0, y0, z0 = coords[:, 0][:, None], coords[:, 1][:, None], (194.0 - coords[:, 2])[:, None]
        if len(fix_idx) > 0:
            z_ev = rsp_fix_cum[ix[fix_idx], iy[fix_idx], vz[fix_idx]][None, :] + z0
            ii = np.interp(z_ev, knots, id_w)
            si = np.interp(z_ev, knots, sig_w)
            d2 = (x0 - vx[fix_idx][None, :]) ** 2 + (y0 - vy[fix_idx][None, :]) ** 2
            beams[:, :, fix_idx] = (2000.0 * ii / (2.0 * np.pi * si ** 2) * np.exp(-d2 / (2.0 * si ** 2)) * vol[fix_idx][None, :])[None, :, :]
        if len(mob_idx) > 0:
            m_ix, m_iy = ix[mob_idx], iy[mob_idx]
            m_vx, m_vy = vx[mob_idx], vy[mob_idx]
            m_wed = rsp_mob_cum[m_ix, m_iy, vz[mob_idx] - 35]
            m_vol = vol[mob_idx]
            for s in range(S):
                acc = np.zeros((K, len(mob_idx)), dtype=np.float64)
                for q, sw in enumerate((1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0)):
                    X_q = dx_all[s, :, q][:, None] + m_vx[None, :]
                    u = np.clip((X_q + 40.0) / 2.0, 0.0, 40.0)
                    i0 = np.floor(u).astype(np.int64)
                    i1 = np.minimum(i0 + 1, 40)
                    fr = u - i0
                    w_ent = (1.0 - fr) * fixed_total[i0, m_iy[None, :]] + fr * fixed_total[i1, m_iy[None, :]]
                    z_ev = w_ent + m_wed[None, :] + z0
                    ii = np.interp(z_ev, knots, id_w)
                    si = np.interp(z_ev, knots, sig_w)
                    d2 = (x0 - X_q) ** 2 + (y0 - m_vy[None, :]) ** 2
                    acc += sw * (2000.0 * ii / (2.0 * np.pi * si ** 2) * np.exp(-d2 / (2.0 * si ** 2)))
                beams[s][:, mob_idx] = acc * m_vol[None, :]
        return beams
"""

SIMUPT_STATIC_NO_WEDGE = """
        # Decoupled/static physics: ignores wedge shift X=x+dx in fixed layers, ignores volume factor, midpoint only
        hu = np.asarray(case["hu"], dtype=np.float64)
        vox = np.asarray(case["vox"], dtype=np.float64)
        dwell = np.asarray(case["dwell"], dtype=np.float64)
        clock = np.asarray(case["clock"], dtype=np.float64)
        traces = np.asarray(case["traces"], dtype=np.float64)
        S, N, L = traces.shape
        K = len(points)
        V = vox.shape[0]
        rsp = np.interp(hu + 1000.0, self.HU_to_RSP[:, 0], self.HU_to_RSP[:, 1])
        rsp_cum = np.cumsum(rsp, axis=2)
        vx, vy = vox[:, 0], vox[:, 1]
        vz = vox[:, 2].astype(np.int64)
        ix = np.rint((vx + 40.0) / 2.0).astype(np.int64)
        iy = np.rint((vy + 30.0) / 2.0).astype(np.int64)
        static_wed = rsp_cum[ix, iy, vz]
        coords = np.array([(*p.coords(), p.t, p.sections) for p in points], dtype=np.float64)
        sec = np.rint(coords[:, 4]).astype(np.int64)
        t_mid = coords[:, 3] + 0.5 * dwell[sec]
        beams = np.zeros((S, K, V), dtype=np.float64)
        x0, y0, z0 = coords[:, 0][:, None], coords[:, 1][:, None], (194.0 - coords[:, 2])[:, None]
        self.mesh_y_mm_wed = np.broadcast_to(vy[None, :], (K, V))
        self.mesh_z_mm_wed = np.broadcast_to(static_wed[None, :], (K, V))
        is_mob = (vz >= 35).astype(np.float64)[None, :]
        for s in range(S):
            dx_m = np.empty(K, dtype=np.float64)
            for i in range(N):
                m = (sec == i)
                if np.any(m):
                    dx_m[m] = np.interp(t_mid[m], clock, traces[s, i, :])
            self.mesh_x_mm_wed = vx[None, :] + dx_m[:, None] * is_mob
            beams[s] = self.generate_beam(x0, y0, z0, 2000.0)
        return beams
"""

OPT_JOINT = """
        from scipy.optimize import minimize
        lab = np.asarray(case["lab"])
        t_mask, b_mask, e_mask = (lab == 0), (lab == 1), (lab == 2)
        N, G = case["gates"].shape
        R = case["ranges"].shape[1]
        M_slot = G * R
        S, K, V = beams.shape
        BT, BB, BE = beams[:, :, t_mask], beams[:, :, b_mask], beams[:, :, e_mask]
        Vt, Vb, Ve = BT.shape[2], BB.shape[2], BE.shape[2]
        w_cold, w_hot, w_mot, w_dist = 1.0 / (0.075 ** 2), 1.0 / (0.050 ** 2), 1.0 / (0.080 ** 2), 0.7 / (4.3 ** 2)
        w_bmax, w_tmax = 250.0, 250.0

        def obj_and_grad(w, ids):
            BT_s, BB_s, BE_s = BT[:, ids, :], BB[:, ids, :], BE[:, ids, :]
            T = np.einsum("n,snv->sv", w, BT_s)
            B = np.einsum("n,snv->sv", w, BB_s)
            E = np.einsum("n,snv->sv", w, BE_s)
            cold_e = np.maximum(9.55 - T, 0.0)
            hot_e = np.maximum(T - 10.40, 0.0)
            T_cent = T - np.mean(T, axis=0, keepdims=True)
            bmax_e = np.maximum(B - 7.8, 0.0)
            tmax_e = np.maximum(T - 11.2, 0.0)
            emax_e = np.maximum(E - 11.2, 0.0)
            val = (
                w_cold * np.mean(cold_e ** 2) + w_hot * np.mean(hot_e ** 2)
                + w_mot * np.mean(T_cent ** 2) + w_dist * np.mean(B ** 2)
                + w_bmax * np.mean(bmax_e ** 2) + w_tmax * np.mean(tmax_e ** 2) + w_tmax * np.mean(emax_e ** 2)
            )
            dT = (
                (-2.0 * w_cold / (S * Vt)) * cold_e + (2.0 * w_hot / (S * Vt)) * hot_e
                + (2.0 * w_mot / (S * Vt)) * T_cent + (2.0 * w_tmax / (S * Vt)) * tmax_e
            )
            dB = (2.0 * w_dist / (S * Vb)) * B + (2.0 * w_bmax / (S * Vb)) * bmax_e
            dE = (2.0 * w_tmax / (S * Ve)) * emax_e
            g = np.einsum("sv,snv->n", dT, BT_s) + np.einsum("sv,snv->n", dB, BB_s) + np.einsum("sv,snv->n", dE, BE_s)
            return float(val), g

        ids = np.zeros(N, dtype=np.int64)
        for i in range(N):
            c0 = i * M_slot
            bt_i = BT[:, c0:c0 + M_slot, :]
            bb_i = BB[:, c0:c0 + M_slot, :]
            t_mean = np.mean(bt_i, axis=0)
            t_var = np.mean((bt_i - t_mean[None, :, :]) ** 2, axis=(0, 2))
            t_pow = np.sum(t_mean, axis=1)
            b_pow = np.mean(bb_i ** 2, axis=(0, 2))
            score = t_pow - 4.0 * np.sqrt(t_var) * Vt - 0.25 * np.sqrt(b_pow) * Vt
            ids[i] = c0 + int(np.argmax(score))

        w = np.full(N, 0.5, dtype=np.float64)
        bounds = [(0.0, 2.5)] * N
        w = minimize(obj_and_grad, w, args=(ids,), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60}).x

        for _ in range(6):
            T = np.einsum("n,snv->sv", w, BT[:, ids, :])
            B = np.einsum("n,snv->sv", w, BB[:, ids, :])
            E = np.einsum("n,snv->sv", w, BE[:, ids, :])
            changed = 0
            for i in range(N):
                cur, wi = ids[i], w[i]
                T_base = T - wi * BT[:, cur, :]
                B_base = B - wi * BB[:, cur, :]
                E_base = E - wi * BE[:, cur, :]
                c0 = i * M_slot
                bt_c, bb_c, be_c = BT[:, c0:c0 + M_slot, :], BB[:, c0:c0 + M_slot, :], BE[:, c0:c0 + M_slot, :]
                best_val, best_c, best_w = np.inf, cur, wi
                for wt in (wi, 0.0, min(2.5, max(0.25, wi * 0.65)), min(2.5, max(0.4, wi * 1.35))):
                    Tc = T_base[:, None, :] + wt * bt_c
                    Bc = B_base[:, None, :] + wt * bb_c
                    Ec = E_base[:, None, :] + wt * be_c
                    vals = (
                        w_cold * np.mean(np.maximum(9.55 - Tc, 0.0) ** 2, axis=(0, 2))
                        + w_hot * np.mean(np.maximum(Tc - 10.40, 0.0) ** 2, axis=(0, 2))
                        + w_mot * np.mean((Tc - np.mean(Tc, axis=0, keepdims=True)) ** 2, axis=(0, 2))
                        + w_dist * np.mean(Bc ** 2, axis=(0, 2))
                        + w_bmax * np.mean(np.maximum(Bc - 7.8, 0.0) ** 2, axis=(0, 2))
                        + w_tmax * np.mean(np.maximum(Tc - 11.2, 0.0) ** 2, axis=(0, 2))
                        + w_tmax * np.mean(np.maximum(Ec - 11.2, 0.0) ** 2, axis=(0, 2))
                    )
                    j = int(np.argmin(vals))
                    if vals[j] < best_val:
                        best_val, best_c, best_w = float(vals[j]), c0 + j, wt
                if best_c != cur or abs(best_w - wi) > 1e-12:
                    if best_c != cur:
                        changed += 1
                    ids[i], w[i] = best_c, best_w
                    T = T_base + best_w * BT[:, best_c, :]
                    B = B_base + best_w * BB[:, best_c, :]
                    E = E_base + best_w * BE[:, best_c, :]
            w = minimize(obj_and_grad, w, args=(ids,), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 80}).x
            if changed == 0:
                break
        return ids, np.clip(w, 0.0, 2.5)
"""

OPT_RELAX_ROUND = """
        from scipy.optimize import minimize
        lab = np.asarray(case["lab"])
        t_mask, b_mask = (lab == 0), (lab == 1)
        N, G = case["gates"].shape
        R = case["ranges"].shape[1]
        M_slot = G * R
        S, K, V = beams.shape
        BT, BB = beams[:, :, t_mask], beams[:, :, b_mask]
        Vt, Vb = BT.shape[2], BB.shape[2]

        def obj_all(wk):
            T = np.einsum("k,skv->sv", wk, BT)
            B = np.einsum("k,skv->sv", wk, BB)
            ce, he = np.maximum(9.55 - T, 0.0), np.maximum(T - 10.40, 0.0)
            tc = T - np.mean(T, axis=0, keepdims=True)
            val = 180.0 * np.mean(ce ** 2) + 400.0 * np.mean(he ** 2) + 150.0 * np.mean(tc ** 2) + 0.04 * np.mean(B ** 2)
            dT = (-360.0 / (S * Vt)) * ce + (800.0 / (S * Vt)) * he + (300.0 / (S * Vt)) * tc
            dB = (0.08 / (S * Vb)) * B
            return float(val), np.einsum("sv,skv->k", dT, BT) + np.einsum("sv,skv->k", dB, BB)

        res = minimize(obj_all, np.full(K, 0.05), jac=True, method="L-BFGS-B", bounds=[(0.0, 2.5)] * K, options={"maxiter": 80})
        wk = res.x.reshape(N, M_slot)
        ids = np.arange(N, dtype=np.int64) * M_slot + np.argmax(wk, axis=1)
        BT_s, BB_s = BT[:, ids, :], BB[:, ids, :]

        def obj_n(w):
            T = np.einsum("n,snv->sv", w, BT_s)
            B = np.einsum("n,snv->sv", w, BB_s)
            ce, he = np.maximum(9.55 - T, 0.0), np.maximum(T - 10.40, 0.0)
            tc = T - np.mean(T, axis=0, keepdims=True)
            val = 180.0 * np.mean(ce ** 2) + 400.0 * np.mean(he ** 2) + 150.0 * np.mean(tc ** 2) + 0.04 * np.mean(B ** 2)
            dT = (-360.0 / (S * Vt)) * ce + (800.0 / (S * Vt)) * he + (300.0 / (S * Vt)) * tc
            dB = (0.08 / (S * Vb)) * B
            return float(val), np.einsum("sv,snv->n", dT, BT_s) + np.einsum("sv,snv->n", dB, BB_s)

        w = minimize(obj_n, np.max(wk, axis=1), jac=True, method="L-BFGS-B", bounds=[(0.0, 2.5)] * N, options={"maxiter": 100}).x
        return ids, np.clip(w, 0.0, 2.5)
"""

OPT_KIN_GATE_RANGE_JOINT = """
        from scipy.optimize import minimize
        lab = np.asarray(case["lab"])
        t_mask, b_mask, e_mask = (lab == 0), (lab == 1), (lab == 2)
        N, G = case["gates"].shape
        R = case["ranges"].shape[1]
        S, K, V = beams.shape
        clock, traces, gates, delay, dwell = case["clock"], case["traces"], case["gates"], case["delay"], case["dwell"]

        # Step 1: Pick best gate per slot by delay-aware min-std(dx)
        sub_cols = []
        for i in range(N):
            best_g, best_s = 0, np.inf
            md = float(np.mean(delay[i]))
            for g in range(G):
                t_mid = float(gates[i, g]) + md + 0.5 * float(dwell[i])
                dxs = [np.interp(t_mid, clock, traces[s, i]) for s in range(S)]
                sd = float(np.std(dxs))
                if sd < best_s:
                    best_s, best_g = sd, g
            c0 = (i * G + best_g) * R
            sub_cols.extend(range(c0, c0 + R))
        sub_cols = np.array(sub_cols, dtype=np.int64)
        sub_beams = beams[:, sub_cols, :]

        # Step 2: Full joint range + weight coordinate descent & L-BFGS-B on the selected gates
        BT, BB, BE = sub_beams[:, :, t_mask], sub_beams[:, :, b_mask], sub_beams[:, :, e_mask]
        Vt, Vb, Ve = BT.shape[2], BB.shape[2], BE.shape[2]
        w_cold, w_hot, w_mot, w_dist = 1.0 / (0.075 ** 2), 1.0 / (0.050 ** 2), 1.0 / (0.080 ** 2), 0.7 / (4.3 ** 2)
        w_bmax, w_tmax = 250.0, 250.0

        def obj_and_grad(w, s_ids):
            BT_s, BB_s, BE_s = BT[:, s_ids, :], BB[:, s_ids, :], BE[:, s_ids, :]
            T = np.einsum("n,snv->sv", w, BT_s)
            B = np.einsum("n,snv->sv", w, BB_s)
            E = np.einsum("n,snv->sv", w, BE_s)
            cold_e, hot_e = np.maximum(9.55 - T, 0.0), np.maximum(T - 10.40, 0.0)
            T_cent = T - np.mean(T, axis=0, keepdims=True)
            bmax_e, tmax_e, emax_e = np.maximum(B - 7.8, 0.0), np.maximum(T - 11.2, 0.0), np.maximum(E - 11.2, 0.0)
            val = (
                w_cold * np.mean(cold_e ** 2) + w_hot * np.mean(hot_e ** 2) + w_mot * np.mean(T_cent ** 2)
                + w_dist * np.mean(B ** 2) + w_bmax * np.mean(bmax_e ** 2)
                + w_tmax * np.mean(tmax_e ** 2) + w_tmax * np.mean(emax_e ** 2)
            )
            dT = (-2.0 * w_cold / (S * Vt)) * cold_e + (2.0 * w_hot / (S * Vt)) * hot_e + (2.0 * w_mot / (S * Vt)) * T_cent + (2.0 * w_tmax / (S * Vt)) * tmax_e
            dB = (2.0 * w_dist / (S * Vb)) * B + (2.0 * w_bmax / (S * Vb)) * bmax_e
            dE = (2.0 * w_tmax / (S * Ve)) * emax_e
            return float(val), np.einsum("sv,snv->n", dT, BT_s) + np.einsum("sv,snv->n", dB, BB_s) + np.einsum("sv,snv->n", dE, BE_s)

        s_ids = np.arange(N, dtype=np.int64) * R
        w = minimize(obj_and_grad, np.full(N, 0.5), args=(s_ids,), jac=True, method="L-BFGS-B", bounds=[(0.0, 2.5)] * N, options={"maxiter": 60}).x
        for _ in range(6):
            T = np.einsum("n,snv->sv", w, BT[:, s_ids, :])
            B = np.einsum("n,snv->sv", w, BB[:, s_ids, :])
            E = np.einsum("n,snv->sv", w, BE[:, s_ids, :])
            changed = 0
            for i in range(N):
                cur, wi = s_ids[i], w[i]
                Tb, Bb, Eb = T - wi * BT[:, cur, :], B - wi * BB[:, cur, :], E - wi * BE[:, cur, :]
                c0 = i * R
                bt_c, bb_c, be_c = BT[:, c0:c0 + R, :], BB[:, c0:c0 + R, :], BE[:, c0:c0 + R, :]
                best_val, best_c, best_w = np.inf, cur, wi
                for wt in (wi, 0.0, min(2.5, max(0.25, wi * 0.65)), min(2.5, max(0.4, wi * 1.35))):
                    Tc, Bc, Ec = Tb[:, None, :] + wt * bt_c, Bb[:, None, :] + wt * bb_c, Eb[:, None, :] + wt * be_c
                    vals = (
                        w_cold * np.mean(np.maximum(9.55 - Tc, 0.0) ** 2, axis=(0, 2))
                        + w_hot * np.mean(np.maximum(Tc - 10.40, 0.0) ** 2, axis=(0, 2))
                        + w_mot * np.mean((Tc - np.mean(Tc, axis=0, keepdims=True)) ** 2, axis=(0, 2))
                        + w_dist * np.mean(Bc ** 2, axis=(0, 2))
                        + w_bmax * np.mean(np.maximum(Bc - 7.8, 0.0) ** 2, axis=(0, 2))
                        + w_tmax * np.mean(np.maximum(Tc - 11.2, 0.0) ** 2, axis=(0, 2))
                        + w_tmax * np.mean(np.maximum(Ec - 11.2, 0.0) ** 2, axis=(0, 2))
                    )
                    j = int(np.argmin(vals))
                    if vals[j] < best_val:
                        best_val, best_c, best_w = float(vals[j]), c0 + j, wt
                if best_c != cur or abs(best_w - wi) > 1e-12:
                    if best_c != cur:
                        changed += 1
                    s_ids[i], w[i] = best_c, best_w
                    T, B, E = Tb + best_w * BT[:, best_c, :], Bb + best_w * BB[:, best_c, :], Eb + best_w * BE[:, best_c, :]
            w = minimize(obj_and_grad, w, args=(s_ids,), jac=True, method="L-BFGS-B", bounds=[(0.0, 2.5)] * N, options={"maxiter": 80}).x
            if changed == 0:
                break
        return sub_cols[s_ids], np.clip(w, 0.0, 2.5)
"""

OPT_MEAN_BEAM_JOINT = """
        # Full joint discrete-continuous solver optimizing ONLY scenario-mean beams (ignoring motion variance)
        b_mean = np.mean(beams, axis=0, keepdims=True)
        beams = b_mean
""" + OPT_JOINT

OPT_STRONG_CD_LBFGS = """
        from scipy.optimize import nnls, minimize
        n = len(case["couch"])
        size = beams.shape[1]
        group = np.arange(size).reshape(n, -1)
        target, distal, skin = [beams[:, :, case["lab"] == i].transpose(1, 0, 2).copy() for i in range(3)]
        mean = target.mean(1, keepdims=True)
        mat = np.concatenate([(x / np.sqrt(x.shape[-1])).reshape(size, -1)
                              for x in (target, 2.0 * (target - mean), 0.13 * distal)], axis=1)
        gram = (mat @ mat.T) / len(beams)
        gram.flat[::size + 1] += 1e-4
        diag = gram.diagonal()
        rhs = 10.0 * mean.mean((1, 2))
        rng = np.random.default_rng(777)

        def refit(ids):
            L = np.linalg.cholesky(gram[np.ix_(ids, ids)])
            weights = nnls(L.T, np.linalg.solve(L, rhs[ids]))[0]
            return -weights @ rhs[ids], weights

        def relax():
            ids = rng.choice(group.shape[1], n) + group[:, 0]
            w = np.zeros(n)
            for _ in range(22):
                old = ids.copy()
                for j in rng.permutation(n):
                    cols = group[j]
                    w[j] = 0.0
                    corr = np.maximum(rhs[cols] - gram[cols[:, None], ids] @ w, 0.0)
                    u = corr / diag[cols]
                    k = int(np.argmax(corr * u))
                    ids[j] = cols[k]
                    w[j] = u[k]
                val, w = refit(ids)
                if np.array_equal(ids, old):
                    break
            return val, ids, w

        def finish(state):
            _, ids, w = state
            a = target[ids].reshape(n, -1)
            b = distal[ids].reshape(n, -1)
            s = skin[ids].reshape(n, -1)
            delta = (target[ids] - mean[ids]).reshape(n, -1)
            def f(u):
                dose = u @ a
                outside = u @ b
                comps = [(np.minimum(dose - 9.5, 0.0), a, 0.085),
                         (np.maximum(dose - 10.45, 0.0), a, 0.062),
                         (u @ delta, delta, 0.085),
                         (outside, b, 3.8)]
                g = np.zeros_like(u)
                cost = 0.0
                for e, m, tol in comps:
                    scale = 1.0 / (tol ** 2 * len(e))
                    loss = scale * (e @ e)
                    cost += loss ** 4
                    g += 8.0 * loss ** 3 * scale * (m @ e)
                for e, m in ((np.maximum(u @ s - 9.9, 0.0), s), (np.maximum(outside - 7.5, 0.0), b)):
                    cost += 3.0 * (e @ e)
                    g += 6.0 * (m @ e)
                return cost, g
            res = minimize(f, w, method="L-BFGS-B", jac=True, bounds=[(0.0, 2.5)] * n,
                           options=dict(maxiter=200, ftol=1e-10, maxcor=18))
            return res.fun, ids, res.x

        _, ids, w = min([finish(relax()) for _ in range(10)], key=lambda x: x[0])
        return ids, np.clip(w, 0.0, 2.5)
"""


def main():
    mode = sys.argv[1]
    if mode == "nop":
        return
    elif mode == "standalone_bypass":
        replace_body("TimeCalculation/SVB.py", SVB_EXACT)
        replace_body("Simulations/SimuPT.py", SIMUPT_BYPASS)
        replace_body("WeightOptimisation/Optimisation.py", OPT_JOINT)
    elif mode == "decoupled_static":
        replace_body("TimeCalculation/SVB.py", SVB_EXACT)
        replace_body("Simulations/SimuPT.py", SIMUPT_STATIC_NO_WEDGE)
        replace_body("WeightOptimisation/Optimisation.py", OPT_RELAX_ROUND)
    elif mode == "strong_relax_round":
        replace_body("TimeCalculation/SVB.py", SVB_EXACT)
        replace_body("Simulations/SimuPT.py", SIMUPT_EXACT)
        replace_body("WeightOptimisation/Optimisation.py", OPT_RELAX_ROUND)
    elif mode == "strong_kin_gate_range_joint":
        replace_body("TimeCalculation/SVB.py", SVB_EXACT)
        replace_body("Simulations/SimuPT.py", SIMUPT_EXACT)
        replace_body("WeightOptimisation/Optimisation.py", OPT_KIN_GATE_RANGE_JOINT)
    elif mode == "strong_mean_beam_joint":
        replace_body("TimeCalculation/SVB.py", SVB_EXACT)
        replace_body("Simulations/SimuPT.py", SIMUPT_EXACT)
        replace_body("WeightOptimisation/Optimisation.py", OPT_MEAN_BEAM_JOINT)
    elif mode == "strong_10restart_cd_lbfgs":
        replace_body("TimeCalculation/SVB.py", SVB_EXACT)
        replace_body("Simulations/SimuPT.py", SIMUPT_EXACT)
        replace_body("WeightOptimisation/Optimisation.py", OPT_STRONG_CD_LBFGS)
    elif mode == "blind_ref_joint":
        replace_body("TimeCalculation/SVB.py", SVB_EXACT)
        replace_body("Simulations/SimuPT.py", SIMUPT_EXACT)
        replace_body("WeightOptimisation/Optimisation.py", OPT_JOINT)
    else:
        raise ValueError(f"Unknown control mode: {mode}")


if __name__ == "__main__":
    main()

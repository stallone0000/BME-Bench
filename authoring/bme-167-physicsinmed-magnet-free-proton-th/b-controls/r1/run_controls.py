"""Build and execute all independent wrong controls (+ independent oracle) against the frozen tests/test.sh."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-167-physicsinmed-magnet-free-proton-th")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
OUT_ROOT = Path("/data/shared/benchmarks/bme-bench/authoring/bme-167-physicsinmed-magnet-free-proton-th/b-controls/r1/control_runs")
IMAGE = "bmebench-b-bme-167-physicsinmed-magnet-free-proton-th:verify"

# Exact prefixes from starter files
def _patch_method(rel_path: str, body_code: str) -> str:
    src = (ENV_DIR / rel_path).read_text()
    needle = "        raise NotImplementedError"
    idx = src.rindex(needle)
    return src[:idx] + body_code


SVB_EXACT = """        couch = np.asarray(case["couch"], dtype=np.float64)
        gates = np.asarray(case["gates"], dtype=np.float64)
        delay = np.asarray(case["delay"], dtype=np.float64)
        ranges = np.asarray(case["ranges"], dtype=np.float64)
        n, g = gates.shape
        r = ranges.shape[1]
        pts = []
        for i in range(n):
            cx = float(couch[i, 0])
            cy = float(couch[i, 1])
            for gi in range(g):
                tg = float(gates[i, gi])
                for ri in range(r):
                    pts.append(Point(x=cx, y=cy, z=float(ranges[i, ri]), t=tg + float(delay[i, ri]), section=i))
        return pts
"""

SIMUPT_EXACT = """        hu = np.asarray(case["hu"], dtype=np.float64)
        vox = np.asarray(case["vox"], dtype=np.int64)
        dwell = np.asarray(case["dwell"], dtype=np.float64)
        clock = np.asarray(case["clock"], dtype=np.float64)
        traces = np.asarray(case["traces"], dtype=np.float64)

        n, g = case["gates"].shape
        r = case["ranges"].shape[1]
        s_cnt = traces.shape[0]
        v_cnt = vox.shape[0]
        gr = g * r
        k_cnt = len(points)

        rsp = np.interp(hu + 1000.0, self.HU_to_RSP[:, 0], self.HU_to_RSP[:, 1])
        ix = (vox[:, 0] + 40) // 2
        iy = (vox[:, 1] + 30) // 2
        iz = vox[:, 2]
        vx = vox[:, 0].astype(np.float64)
        vy = vox[:, 1].astype(np.float64)
        is_mob = iz >= 35
        mob_idx = np.where(is_mob)[0]
        fix_idx = np.where(~is_mob)[0]

        vol_factor = 0.5 * (rsp[ix, iy, iz] + rsp[ix, iy, iz + 1])
        fixed_cum_xy = np.sum(rsp[:, :, :35], axis=2)
        rsp_cum = np.cumsum(rsp, axis=2)
        fixed_depth = rsp_cum[ix, iy, iz]
        mob_tail = rsp_cum[ix, iy, iz] - rsp_cum[ix, iy, 34]

        beams = np.zeros((s_cnt, k_cnt, v_cnt), dtype=np.float64)
        fracs = (1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0)

        for i in range(n):
            k0 = i * gr
            pts_i = points[k0:k0 + gr]
            x0 = float(pts_i[0].x)
            y0 = float(pts_i[0].y)
            z0 = np.array([194.0 - float(p.z) for p in pts_i], dtype=np.float64)
            t0 = np.array([float(p.t) for p in pts_i], dtype=np.float64)
            d_i = float(dwell[i])
            t_samp = np.stack([t0, t0 + 0.5 * d_i, t0 + d_i], axis=-1)

            if len(fix_idx) > 0:
                self.mesh_x_mm_wed = vx[fix_idx][None, :]
                self.mesh_y_mm_wed = vy[fix_idx][None, :]
                self.mesh_z_mm_wed = fixed_depth[fix_idx][None, :]
                dose_f = self.generate_beam(x0, y0, z0[:, None], 2000.0) * vol_factor[fix_idx][None, :]
                beams[:, k0:k0 + gr, fix_idx] = dose_f[None, :, :]

            if len(mob_idx) > 0:
                m_iy = iy[mob_idx]
                m_vx = vx[mob_idx]
                m_vy = vy[mob_idx]
                m_tail = mob_tail[mob_idx]
                dx_all = np.empty((s_cnt, gr, 3), dtype=np.float64)
                for s in range(s_cnt):
                    dx_all[s] = np.interp(t_samp, clock, traces[s, i])
                acc = np.zeros((s_cnt, gr, len(mob_idx)), dtype=np.float64)
                for q, frac in enumerate(fracs):
                    X_q = m_vx[None, None, :] + dx_all[:, :, q][:, :, None]
                    u_pos = np.clip((X_q + 40.0) * 0.5, 0.0, 40.0)
                    lo = np.minimum(np.floor(u_pos).astype(np.int64), 39)
                    alpha = u_pos - lo
                    fixed_wed = (1.0 - alpha) * fixed_cum_xy[lo, m_iy[None, None, :]] + alpha * fixed_cum_xy[lo + 1, m_iy[None, None, :]]
                    self.mesh_x_mm_wed = X_q
                    self.mesh_y_mm_wed = np.broadcast_to(m_vy[None, None, :], X_q.shape)
                    self.mesh_z_mm_wed = fixed_wed + m_tail[None, None, :]
                    acc += frac * self.generate_beam(x0, y0, z0[None, :, None], 2000.0)
                beams[:, k0:k0 + gr, mob_idx] = acc * vol_factor[mob_idx][None, None, :]
        return beams
"""

# Control 2: Standalone bypass that reimplements the Gaussian inline WITHOUT calling self.generate_beam
# and loads beam.dat directly instead of using self.lookup_ID / self.HU_to_RSP!
SIMUPT_BYPASS = """        from pathlib import Path
        hu = np.asarray(case["hu"], dtype=np.float64)
        vox = np.asarray(case["vox"], dtype=np.int64)
        dwell = np.asarray(case["dwell"], dtype=np.float64)
        clock = np.asarray(case["clock"], dtype=np.float64)
        traces = np.asarray(case["traces"], dtype=np.float64)
        n, g = case["gates"].shape
        r = case["ranges"].shape[1]
        s_cnt, v_cnt, gr = traces.shape[0], vox.shape[0], g * r
        raw = np.loadtxt(Path(__file__).with_name("beam.dat"))
        lid, lsig = raw[:, 0], raw[:, 1]
        knots = np.arange(len(lid), dtype=np.float64)
        hu_rsp = np.array([[-2.80,0.0026],[794.05,0.7933],[800.42,0.8],[899.03,0.94855],[1024.72,1.02548],[1075.93,1.07548],[1136.03,1.08798],[1150.42,1.09519],[1254.2,1.1432],[1428.17,1.2313],[1823.79,1.421],[2410.21,1.7041]])
        rsp = np.interp(hu + 1000.0, hu_rsp[:, 0], hu_rsp[:, 1])
        ix, iy, iz = (vox[:, 0] + 40) // 2, (vox[:, 1] + 30) // 2, vox[:, 2]
        vx, vy = vox[:, 0].astype(np.float64), vox[:, 1].astype(np.float64)
        vol_factor = 0.5 * (rsp[ix, iy, iz] + rsp[ix, iy, iz + 1])
        fixed_cum_xy = np.sum(rsp[:, :, :35], axis=2)
        rsp_cum = np.cumsum(rsp, axis=2)
        beams = np.zeros((s_cnt, len(points), v_cnt), dtype=np.float64)
        mob_idx = np.where(iz >= 35)[0]
        fix_idx = np.where(iz < 35)[0]
        for i in range(n):
            k0 = i * gr
            pts_i = points[k0:k0 + gr]
            x0, y0 = float(pts_i[0].x), float(pts_i[0].y)
            z0 = np.array([194.0 - float(p.z) for p in pts_i])
            t0 = np.array([float(p.t) for p in pts_i])
            t_samp = np.stack([t0, t0 + 0.5 * dwell[i], t0 + dwell[i]], axis=-1)
            if len(fix_idx):
                wed = rsp_cum[ix[fix_idx], iy[fix_idx], iz[fix_idx]][None, :] + z0[:, None]
                idi, sigi = np.interp(wed, knots, lid), np.interp(wed, knots, lsig)
                df = 2000.0 * idi / (2*np.pi*sigi**2) * np.exp(-((x0-vx[fix_idx])[None,:]**2 + (y0-vy[fix_idx])[None,:]**2)/(2*sigi**2)) * vol_factor[fix_idx][None,:]
                beams[:, k0:k0+gr, fix_idx] = df[None, :, :]
            if len(mob_idx):
                m_iy, m_vx, m_vy = iy[mob_idx], vx[mob_idx], vy[mob_idx]
                m_tail = rsp_cum[ix[mob_idx], m_iy, iz[mob_idx]] - rsp_cum[ix[mob_idx], m_iy, 34]
                dx_all = np.array([np.interp(t_samp, clock, traces[s, i]) for s in range(s_cnt)])
                acc = np.zeros((s_cnt, gr, len(mob_idx)))
                for q, frac in enumerate((1/6, 4/6, 1/6)):
                    X_q = m_vx[None, None, :] + dx_all[:, :, q][:, :, None]
                    u = np.clip((X_q + 40.0) * 0.5, 0.0, 40.0)
                    lo = np.minimum(np.floor(u).astype(np.int64), 39)
                    a = u - lo
                    fw = (1-a)*fixed_cum_xy[lo, m_iy[None,None,:]] + a*fixed_cum_xy[lo+1, m_iy[None,None,:]]
                    wed = fw + m_tail[None,None,:] + z0[None,:,None]
                    idi, sigi = np.interp(wed, knots, lid), np.interp(wed, knots, lsig)
                    acc += frac * 2000.0 * idi / (2*np.pi*sigi**2) * np.exp(-((x0-X_q)**2 + (y0-m_vy[None,None,:])**2)/(2*sigi**2))
                beams[:, k0:k0+gr, mob_idx] = acc * vol_factor[mob_idx][None, None, :]
        return beams
"""

# Control 3: Decoupled static/naive optimizer (picks mid-range, gate 0, uniform quantized weights scaled to mean 10 Gy)
OPT_DECOUPLED_NAIVE = """        gates = case["gates"]
        n, g = gates.shape
        r = case["ranges"].shape[1]
        gr = g * r
        live = case["live"]
        t_mask = case["lab"] == 0
        # Naive: pick gate 0, middle range for every slot
        loc = (0 * r) + (r // 2)
        ids = np.arange(n, dtype=np.int64) * gr + loc
        sel_t = beams[:, ids, :][:, :, t_mask]
        # Uniform weight scaled to hit ~10 Gy mean target dose
        unit_dose = np.einsum("si,siv->sv", live, sel_t)
        m = float(np.mean(unit_dose))
        w_val = 10.0 / m if m > 1e-9 else 0.0
        w_q = np.clip(np.round(w_val * 8.0), 0, 20) / 8.0
        w = np.full(n, w_q, dtype=np.float64)
        return ids, w
"""

# Control 4: Strong Competent Baseline (full-K L-BFGS-B + top-1 projection + exact path-heat continuous refit + nearest q/8)
OPT_STRONG_BASELINE = """        from scipy.optimize import minimize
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
        Mt = int(np.sum(t_mask))
        Md = int(np.sum(d_mask))

        L0_k = np.repeat((live * (stage == 0)[None, :]).astype(np.float64), GR, axis=1)
        L1_k = np.repeat((live * (stage <= 1)[None, :]).astype(np.float64), GR, axis=1)
        L2_k = np.repeat(live.astype(np.float64), GR, axis=1)
        bt = beams[:, :, t_mask]
        bd = beams[:, :, d_mask]
        loss_k = np.tile(loss[:, None, :], (1, G, 1)).reshape(K)
        has_multi = len(np.unique(stage)) > 1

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

        sel_t = beams[:, ids, :][:, :, t_mask]
        sel_d = beams[:, ids, :][:, :, d_mask]
        L0 = (live * (stage == 0)[None, :]).astype(np.float64)
        L1 = (live * (stage <= 1)[None, :]).astype(np.float64)
        L2 = live.astype(np.float64)
        g_s = loc // R
        r_s = loc % R
        ends = origin + gates[np.arange(N), g_s] + delay[np.arange(N), r_s] + dwell
        losses = loss[np.arange(N), r_s]
        M_paths = []
        for s in range(S):
            ps = np.where(live[s] == 1)[0]
            diff = ends[ps, None] - ends[ps][None, :]
            M = np.tril(np.exp(-np.maximum(diff, 0.0) / 28000.0)) * losses[ps][None, :]
            M_paths.append((ps, M))

        def fn_refit(w):
            C2 = np.einsum("si,siv->sv", L2 * w[None, :], sel_t)
            B2 = np.einsum("si,siv->sv", L2 * w[None, :], sel_d)
            e2 = C2 - 10.0
            m2 = C2 - C2.mean(axis=0, keepdims=True)
            f = 2.5 * np.mean(e2 ** 2) + 30.0 * np.mean(m2 ** 2) + 0.035 * np.mean(B2 ** 2)
            g2 = (5.0 / (S * Mt)) * np.einsum("sv,siv->si", e2, sel_t)
            gm = (60.0 / (S * Mt)) * np.einsum("sv,siv->si", m2, sel_t)
            gd = (0.07 / (S * Md)) * np.einsum("sv,siv->si", B2, sel_d)
            grad = ((g2 + gm + gd) * L2).sum(axis=0)
            if has_multi:
                C0 = np.einsum("si,siv->sv", L0 * w[None, :], sel_t)
                C1 = np.einsum("si,siv->sv", L1 * w[None, :], sel_t)
                e0 = C0 - (10.0 / 3.0)
                e1 = C1 - (20.0 / 3.0)
                f += 2.5 * 0.5 * (np.mean(e0 ** 2) + np.mean(e1 ** 2))
                grad += ((2.5 / (S * Mt)) * np.einsum("sv,siv->si", e0, sel_t) * L0 + (2.5 / (S * Mt)) * np.einsum("sv,siv->si", e1, sel_t) * L1).sum(axis=0)
            for ps, M in M_paths:
                over = np.maximum(M @ w[ps] - 2.75, 0.0)
                if np.any(over > 0):
                    f += 4.0 * float(np.sum(over ** 2))
                    grad[ps] += 8.0 * (M.T @ over)
            return float(f), grad

        w_init = np.clip(x_mat.sum(axis=1), 0.0, 2.5)
        res2 = minimize(fn_refit, w_init, jac=True, method="L-BFGS-B", bounds=[(0.0, 2.5)] * N, options={"maxiter": 200})
        w_q = np.clip(np.round(res2.x * 8.0), 0, 20) / 8.0
        return ids, w_q
"""

# Control 5: Independent blind coupled oracle (to verify our frozen test.sh end-to-end!)
OPT_INDEP_ORACLE = """        import math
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
"""


def run_control(name: str, svb: str | None, simupt: str | None, opt: str | None) -> dict:
    cdir = OUT_ROOT / name
    cdir.mkdir(parents=True, exist_ok=True)
    log_dir = cdir / "logs"
    log_dir.mkdir(exist_ok=True)

    mounts = [
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{log_dir}:/logs/verifier",
    ]
    if svb is not None:
        p = cdir / "SVB.py"
        p.write_text(_patch_method("TimeCalculation/SVB.py", svb))
        mounts += ["-v", f"{p}:/workspace/TimeCalculation/SVB.py:ro"]
    if simupt is not None:
        p = cdir / "SimuPT.py"
        p.write_text(_patch_method("Simulations/SimuPT.py", simupt))
        mounts += ["-v", f"{p}:/workspace/Simulations/SimuPT.py:ro"]
    if opt is not None:
        p = cdir / "Optimisation.py"
        p.write_text(_patch_method("WeightOptimisation/Optimisation.py", opt))
        mounts += ["-v", f"{p}:/workspace/WeightOptimisation/Optimisation.py:ro"]

    cmd = ["docker", "run", "--rm", *mounts, IMAGE, "bash", "/tests/test.sh"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    res_path = log_dir / "results.json"
    rew_path = log_dir / "reward.txt"
    res = json.loads(res_path.read_text()) if res_path.exists() else {}
    rew = float(rew_path.read_text().strip()) if rew_path.exists() else -1.0
    print(f"\n=== CONTROL: {name} ===")
    print(f"  reward={rew} | counts={res.get('counts')} | elapsed={res.get('elapsed_sec', 0):.2f}s")
    for fam, finfo in res.get("families", {}).items():
        print(f"    [{'PASS' if finfo['passed'] else 'FAIL'}] {fam}: {finfo['pass']}/{finfo['total']}")
    return {"name": name, "reward": rew, "results": res, "stdout": proc.stdout, "stderr": proc.stderr}


def run_r0_archived_winner() -> dict:
    name = "ctrl6_r0_archived_winner"
    cdir = OUT_ROOT / name
    cdir.mkdir(parents=True, exist_ok=True)
    log_dir = cdir / "logs"
    log_dir.mkdir(exist_ok=True)
    r0_dir = Path("/data/shared/benchmarks/bme-bench/authoring/bme-167-physicsinmed-magnet-free-proton-th/a-controls/r0_winner")
    cmd = [
        "docker", "run", "--rm",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{log_dir}:/logs/verifier",
        "-v", f"{r0_dir}:/private/a-controls/r0_winner:ro",
        IMAGE,
        "bash", "-c", "bash /private/a-controls/r0_winner/install.sh && bash /tests/test.sh",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    res_path = log_dir / "results.json"
    rew_path = log_dir / "reward.txt"
    res = json.loads(res_path.read_text()) if res_path.exists() else {}
    rew = float(rew_path.read_text().strip()) if rew_path.exists() else -1.0
    print(f"\n=== CONTROL: {name} ===")
    print(f"  reward={rew} | counts={res.get('counts')} | elapsed={res.get('elapsed_sec', 0):.2f}s")
    for fam, finfo in res.get("families", {}).items():
        print(f"    [{'PASS' if finfo['passed'] else 'FAIL'}] {fam}: {finfo['pass']}/{finfo['total']}")
    return {"name": name, "reward": rew, "results": res, "stdout": proc.stdout, "stderr": proc.stderr}


if __name__ == "__main__":
    summary = []
    summary.append(run_control("ctrl1_nop", None, None, None))
    summary.append(run_control("ctrl2_standalone_bypass", SVB_EXACT, SIMUPT_BYPASS, OPT_INDEP_ORACLE))
    summary.append(run_control("ctrl3_decoupled_static_naive", SVB_EXACT, SIMUPT_EXACT, OPT_DECOUPLED_NAIVE))
    summary.append(run_control("ctrl4_strong_competent_baseline", SVB_EXACT, SIMUPT_EXACT, OPT_STRONG_BASELINE))
    summary.append(run_control("ctrl5_independent_blind_oracle", SVB_EXACT, SIMUPT_EXACT, OPT_INDEP_ORACLE))
    summary.append(run_r0_archived_winner())
    (OUT_ROOT / "summary.json").write_text(json.dumps(
        [{"name": s["name"], "reward": s["reward"], "counts": s["results"].get("counts"), "elapsed_sec": s["results"].get("elapsed_sec")} for s in summary],
        indent=2,
    ))

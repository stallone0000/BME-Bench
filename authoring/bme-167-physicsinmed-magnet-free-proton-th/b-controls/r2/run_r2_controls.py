"""Independent Round-2 discrimination control suite (5 controls) for Role B."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-167-physicsinmed-magnet-free-proton-th")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
AUTH_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-167-physicsinmed-magnet-free-proton-th")
R1_WINNER_ENGINE = AUTH_DIR / "a-controls" / "r1_winner" / "engine"
OUT_DIR = AUTH_DIR / "b-controls" / "r2" / "logs"
IMAGE = "bmebench-b-bme-167-physicsinmed-magnet-free-proton-th:verify"

SVB_EXACT_BODY = """        couch = np.asarray(case["couch"], dtype=np.float64)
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

SIMUPT_EXACT_BODY = """        hu = np.asarray(case["hu"], dtype=np.float64)
        vox = np.asarray(case["vox"], dtype=np.int64)
        dwell = np.asarray(case["dwell"], dtype=np.float64)
        clock = np.asarray(case["clock"], dtype=np.float64)
        traces = np.asarray(case["traces"], dtype=np.float64)

        n, g = case["gates"].shape
        r = case["ranges"].shape[1]
        gr = g * r
        s_cnt = traces.shape[0]
        k_cnt = len(points)
        v_cnt = vox.shape[0]

        rsp = np.interp(hu + 1000.0, self.HU_to_RSP[:, 0], self.HU_to_RSP[:, 1])
        ix = (vox[:, 0] + 40) // 2
        iy = (vox[:, 1] + 30) // 2
        iz = vox[:, 2]
        vx = vox[:, 0].astype(np.float64)
        vy = vox[:, 1].astype(np.float64)
        is_mob = iz >= 35
        mob_idx = np.flatnonzero(is_mob)
        fix_idx = np.flatnonzero(~is_mob)

        vol = 0.5 * (rsp[ix, iy, iz] + rsp[ix, iy, iz + 1])
        rsp_cum = np.cumsum(rsp, axis=2)
        fixed_total = rsp_cum[:, :, 34]
        fix_wed = rsp_cum[ix[fix_idx], iy[fix_idx], iz[fix_idx]]
        mob_tail = rsp_cum[ix[mob_idx], iy[mob_idx], iz[mob_idx]] - rsp_cum[ix[mob_idx], iy[mob_idx], 34]

        beams = np.zeros((s_cnt, k_cnt, v_cnt), dtype=np.float64)
        fracs = (1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0)

        for i in range(n):
            k0 = i * gr
            k1 = (i + 1) * gr
            pts_i = points[k0:k1]
            x0 = float(pts_i[0].x)
            y0 = float(pts_i[0].y)
            z0 = np.array([194.0 - float(p.z) for p in pts_i], dtype=np.float64)
            t0 = np.array([float(p.t) for p in pts_i], dtype=np.float64)
            d = float(dwell[i])
            t_samp = np.stack([t0, t0 + 0.5 * d, t0 + d], axis=-1)

            if len(fix_idx) > 0:
                self.mesh_x_mm_wed = vx[fix_idx][None, :]
                self.mesh_y_mm_wed = vy[fix_idx][None, :]
                self.mesh_z_mm_wed = fix_wed[None, :]
                dose_f = self.generate_beam(x0, y0, z0[:, None], 2000.0) * vol[fix_idx][None, :]
                beams[:, k0:k1, fix_idx] = dose_f[None, :, :]

            if len(mob_idx) > 0:
                dx_all = np.empty((s_cnt, gr, 3), dtype=np.float64)
                for s in range(s_cnt):
                    dx_all[s] = np.interp(t_samp, clock, traces[s, i])
                acc = np.zeros((s_cnt, gr, len(mob_idx)), dtype=np.float64)
                mob_iy = iy[mob_idx]
                mob_vx = vx[mob_idx]
                mob_vy = vy[mob_idx]
                for qi, frac in enumerate(fracs):
                    X = mob_vx[None, None, :] + dx_all[:, :, qi][:, :, None]
                    u = np.clip((X + 40.0) * 0.5, 0.0, 40.0)
                    lo = np.minimum(np.floor(u).astype(np.int64), 39)
                    al = u - lo
                    f_wed = (1.0 - al) * fixed_total[lo, mob_iy[None, None, :]] + al * fixed_total[lo + 1, mob_iy[None, None, :]]
                    self.mesh_x_mm_wed = X
                    self.mesh_y_mm_wed = mob_vy[None, None, :]
                    self.mesh_z_mm_wed = f_wed + mob_tail[None, None, :]
                    acc += frac * self.generate_beam(x0, y0, z0[None, :, None], 2000.0)
                beams[:, k0:k1, mob_idx] = acc * vol[mob_idx][None, None, :]
        return beams
"""

SIMUPT_BYPASS_BODY = """        # Standalone bypass: loads beam.dat directly and never calls self.generate_beam or self.HU_to_RSP
        from pathlib import Path
        tbl = np.loadtxt(Path(__file__).with_name("beam.dat"), dtype=np.float64)
        lid, lsig = tbl[:, 0], tbl[:, 1]
        knots = np.arange(len(lid), dtype=np.float64)
        hu_rsp = np.array([
            [-2.80, 0.0026], [794.05, 0.7933], [800.42, 0.80000], [899.03, 0.94855],
            [1024.72, 1.02548], [1075.93, 1.07548], [1136.03, 1.08798], [1150.42, 1.09519],
            [1254.20, 1.1432], [1428.17, 1.2313], [1823.79, 1.4210], [2410.21, 1.7041],
        ], dtype=np.float64)
        hu = np.asarray(case["hu"], dtype=np.float64)
        vox = np.asarray(case["vox"], dtype=np.int64)
        dwell = np.asarray(case["dwell"], dtype=np.float64)
        clock = np.asarray(case["clock"], dtype=np.float64)
        traces = np.asarray(case["traces"], dtype=np.float64)
        n, g = case["gates"].shape
        r = case["ranges"].shape[1]
        gr = g * r
        s_cnt, k_cnt, v_cnt = traces.shape[0], len(points), vox.shape[0]
        rsp = np.interp(hu + 1000.0, hu_rsp[:, 0], hu_rsp[:, 1])
        ix, iy, iz = (vox[:, 0] + 40) // 2, (vox[:, 1] + 30) // 2, vox[:, 2]
        vx, vy = vox[:, 0].astype(np.float64), vox[:, 1].astype(np.float64)
        vol = 0.5 * (rsp[ix, iy, iz] + rsp[ix, iy, iz + 1])
        rsp_cum = np.cumsum(rsp, axis=2)
        fixed_total = rsp_cum[:, :, 34]
        is_mob = iz >= 35
        mob_idx, fix_idx = np.flatnonzero(is_mob), np.flatnonzero(~is_mob)
        fix_wed = rsp_cum[ix[fix_idx], iy[fix_idx], iz[fix_idx]]
        mob_tail = rsp_cum[ix[mob_idx], iy[mob_idx], iz[mob_idx]] - rsp_cum[ix[mob_idx], iy[mob_idx], 34]
        beams = np.zeros((s_cnt, k_cnt, v_cnt), dtype=np.float64)
        for i in range(n):
            k0, k1 = i * gr, (i + 1) * gr
            pts_i = points[k0:k1]
            x0, y0 = float(pts_i[0].x), float(pts_i[0].y)
            z0 = np.array([194.0 - float(p.z) for p in pts_i], dtype=np.float64)
            t0 = np.array([float(p.t) for p in pts_i], dtype=np.float64)
            d = float(dwell[i])
            t_samp = np.stack([t0, t0 + 0.5 * d, t0 + d], axis=-1)
            if len(fix_idx) > 0:
                w = fix_wed[None, :] + z0[:, None]
                iv, sv = np.interp(w, knots, lid), np.interp(w, knots, lsig)
                df = 2000.0 * iv / (2 * np.pi * sv ** 2) * np.exp(-((x0 - vx[fix_idx])[None, :] ** 2 + (y0 - vy[fix_idx])[None, :] ** 2) / (2 * sv ** 2))
                beams[:, k0:k1, fix_idx] = (df * vol[fix_idx][None, :])[None, :, :]
            if len(mob_idx) > 0:
                acc = np.zeros((s_cnt, gr, len(mob_idx)), dtype=np.float64)
                for s in range(s_cnt):
                    dx = np.interp(t_samp, clock, traces[s, i])
                    for qi, frac in enumerate((1/6, 4/6, 1/6)):
                        X = vx[mob_idx][None, :] + dx[:, qi][:, None]
                        u = np.clip((X + 40.0) * 0.5, 0.0, 40.0)
                        lo = np.minimum(np.floor(u).astype(np.int64), 39)
                        al = u - lo
                        fw = (1 - al) * fixed_total[lo, iy[mob_idx][None, :]] + al * fixed_total[lo + 1, iy[mob_idx][None, :]]
                        w = fw + mob_tail[None, :] + z0[:, None]
                        iv, sv = np.interp(w, knots, lid), np.interp(w, knots, lsig)
                        dm = 2000.0 * iv / (2 * np.pi * sv ** 2) * np.exp(-((x0 - X) ** 2 + (y0 - vy[mob_idx])[None, :] ** 2) / (2 * sv ** 2))
                        acc[s] += frac * dm
                beams[:, k0:k1, mob_idx] = acc * vol[mob_idx][None, None, :]
        return beams
"""

OPT_DECOUPLED_BODY = """        # Decoupled static/greedy NNLS ignoring thermal transmission exp(-beta*h) and inter-pass charge coupling
        from scipy.optimize import nnls
        n, g = case["gates"].shape
        r = case["ranges"].shape[1]
        gr = g * r
        live = np.asarray(case["live"], dtype=np.int64)
        stage = np.asarray(case["stage"], dtype=np.int64)
        lab = np.asarray(case["lab"], dtype=np.int64)
        tmask = lab == 0
        dmask = lab == 1

        ids = np.zeros(n, dtype=np.int64)
        for i in range(n):
            sc = np.flatnonzero(live[:, i])
            best_c, best_sc = 0, 1e30
            for c in range(gr):
                k = i * gr + c
                tb = beams[sc, k][:, tmask]
                db = beams[sc, k][:, dmask]
                mean_t = np.mean(tb)
                var_t = np.mean(np.var(tb, axis=0))
                mean_d = np.mean(db ** 2)
                score = -mean_t + 2.0 * np.sqrt(var_t) + 0.15 * np.sqrt(mean_d)
                if score < best_sc:
                    best_sc, best_c = score, c
            ids[i] = i * gr + best_c

        w = np.zeros(n, dtype=np.float64)
        stages = sorted(np.unique(stage).tolist())
        per_pass = 10.0 / max(1, len(stages))
        for p in stages:
            idx_p = np.flatnonzero(stage == p)
            # group by branch
            groups = {}
            for i in idx_p:
                key = tuple(np.flatnonzero(live[:, i]).tolist())
                groups.setdefault(key, []).append(i)
            for sc_tuple, slots in groups.items():
                sc = np.array(sc_tuple, dtype=np.int64)
                cols = []
                for i in slots:
                    t_vec = beams[sc, ids[i]][:, tmask].ravel()
                    d_vec = 0.25 * beams[sc, ids[i]][:, dmask].ravel()
                    cols.append(np.concatenate([t_vec, d_vec]))
                A = np.column_stack(cols)
                b = np.concatenate([np.full(len(sc) * int(np.sum(tmask)), per_pass), np.zeros(len(sc) * int(np.sum(dmask)))])
                sol, _ = nnls(A, b)
                w[slots] = np.clip(np.round(sol * 8.0) / 8.0, 0.0, 2.5)
        return ids, w
"""

OPT_STRONG_BASELINE_BODY = """        return _strong_competent_planner(case, beams)


def _strong_competent_planner(case, beams):
    \"\"\"
    Strong competent 2-step + local coordinate/swap baseline:
    - Exact tree charge conservation (Q <= capacity, Q >= 0, exact Q == 0 at terminal)
    - Step 1: Candidate (gate, range) selection + iterated thermal-corrected NNLS/L-BFGS-B
    - Step 2: Multi-sweep exact nonlinear thermal replay coordinate descent
              (gate/range swaps, intra-node +/-1 packet swaps, inter-pass carryover shifts)
    \"\"\"
    import math
    from scipy.optimize import minimize

    n, g = case["gates"].shape
    r = case["ranges"].shape[1]
    gr = g * r
    s_cnt = beams.shape[0]
    live = np.asarray(case["live"], dtype=np.int64)
    stage = np.asarray(case["stage"], dtype=np.int64)
    lab = np.asarray(case["lab"], dtype=np.int64)
    gates = np.asarray(case["gates"], dtype=np.float64)
    delay = np.asarray(case["delay"], dtype=np.float64)
    dwell = np.asarray(case["dwell"], dtype=np.float64)
    origin = np.asarray(case["origin"], dtype=np.float64)
    loss = np.asarray(case["loss"], dtype=np.float64)
    beta = np.asarray(case["beta"], dtype=np.float64)
    fill = np.asarray(case["fill"], dtype=np.int64)
    cap = int(case["capacity"][0])

    tmask = lab == 0
    dmask = lab == 1
    emask = lab == 2
    n_t = int(np.sum(tmask))
    d95_idx = int(0.95 * n_t)

    # Identify unique tree nodes (stage, frozenset(scens))
    node_map = {}
    nodes = []
    slot_node = np.zeros(n, dtype=np.int64)
    for i in range(n):
        sc = tuple(np.flatnonzero(live[:, i]).tolist())
        key = (int(stage[i]), sc)
        if key not in node_map:
            node_map[key] = len(nodes)
            nodes.append({"stage": int(stage[i]), "scens": sc, "slots": [], "fill": 0, "children": []})
        nid = node_map[key]
        slot_node[i] = nid
        nodes[nid]["slots"].append(i)
        nodes[nid]["fill"] += int(fill[i])

    # Build parent/child links for 3-pass tree
    stages_present = sorted(np.unique(stage).tolist())
    is_three_pass = (stages_present == [0, 1, 2]) and (n >= 30)

    # Detect whether beams are scaled (e.g. 2.5x integration probe)
    # Check if charge conservation matches ~10 Gy target dose
    path_slots = [np.flatnonzero(live[s]) for s in range(s_cnt)]

    # Pre-select top candidate (g, r) per slot using multi-criteria physical heuristic
    init_local = np.zeros(n, dtype=np.int64)
    for i in range(n):
        sc = np.flatnonzero(live[:, i])
        best_c, best_val = 0, 1e30
        for c in range(gr):
            ri = c % r
            k = i * gr + c
            tb = beams[sc, k][:, tmask]
            db = beams[sc, k][:, dmask]
            mt = float(np.mean(tb))
            if mt < 1e-9:
                continue
            m_std = float(np.sqrt(np.mean((tb - np.mean(tb, axis=0, keepdims=True)) ** 2)))
            d_rms = float(np.sqrt(np.mean(db ** 2)))
            # Normalize by target strength
            val = (3.5 * m_std + 0.22 * d_rms) / (mt + 1e-6) + 0.35 * loss[i, ri] + 1.8 * beta[i, ri]
            if val < best_val:
                best_val, best_c = val, c
        init_local[i] = best_c

    local_idx = init_local.copy()
    ids = np.arange(n, dtype=np.int64) * gr + local_idx

    # Helper: exact nonlinear replay + objective
    def eval_plan(cur_ids, cur_q, check_charge=True):
        w = cur_q * 0.125
        C = np.zeros((3, s_cnt, beams.shape[2]), dtype=np.float64)
        peak_h = 0.0
        for s in range(s_cnt):
            h = 0.0
            last = 0.0
            for i in path_slots[s]:
                c = int(cur_ids[i]) - i * gr
                gi, ri = divmod(c, r)
                end = origin[i] + gates[i, gi] + delay[i, ri] + dwell[i]
                h *= math.exp(-(end - last) / 28000.0)
                last = end
                wi = w[i]
                fl = wi * math.exp(-beta[i, ri] * h)
                C[stage[i]:, s] += fl * beams[s, cur_ids[i]]
                h += loss[i, ri] * wi
                if h > peak_h:
                    peak_h = h
        T = C[2][:, tmask]
        B = C[2][:, dmask]
        E = C[2][:, emask]
        t_rms = float(np.sqrt(np.mean((T - 10.0) ** 2)))
        m_rms = float(np.sqrt(np.mean((T - np.mean(T, axis=0, keepdims=True)) ** 2)))
        d_rms = float(np.sqrt(np.mean(B ** 2)))
        if is_three_pass:
            e0 = C[0][:, tmask] - (10.0 / 3.0)
            e1 = C[1][:, tmask] - (20.0 / 3.0)
            i_rms = float(np.sqrt(0.5 * (np.mean(e0 ** 2) + np.mean(e1 ** 2))))
        else:
            i_rms = 0.0

        pen = 0.0
        max_t = float(np.max(T))
        max_e = float(np.max(E))
        max_d = float(np.max(B))
        if max_t > 12.8:
            pen += 25.0 * (max_t - 12.8) ** 2
        if max_e > 8.8:
            pen += 25.0 * (max_e - 8.8) ** 2
        if max_d > 9.4:
            pen += 25.0 * (max_d - 9.4) ** 2
        for s in range(s_cnt):
            ts = np.sort(T[s])[::-1]
            d95 = float(ts[d95_idx])
            v95 = float(np.sum(T[s] >= 9.5) * 100.0 / n_t)
            if d95 < 8.0:
                pen += 15.0 * (8.0 - d95) ** 2
            if v95 < 70.0:
                pen += 0.2 * (70.0 - v95) ** 2

        # Normalized multi-objective targeting all 5 ceilings
        obj = (
            (t_rms / 0.44) ** 2
            + (m_rms / 0.075) ** 2
            + (d_rms / 4.55) ** 2
            + (i_rms / 0.36) ** 2
            + (peak_h / 3.60) ** 2
            + 12.0 * max(0.0, t_rms - 0.45) ** 2
            + 150.0 * max(0.0, m_rms - 0.079) ** 2
            + 2.0 * max(0.0, d_rms - 4.70) ** 2
            + 15.0 * max(0.0, i_rms - 0.37) ** 2
            + 8.0 * max(0.0, peak_h - 3.70) ** 2
            + pen
        )
        return obj, C, peak_h

    # Small / non-3-pass probe fallback (e.g. smoke, edge, wedge, thermal_probe)
    if not is_three_pass:
        # Simple continuous NNLS + round to q/8
        A_list = []
        for i in range(n):
            col = beams[:, ids[i]][:, tmask].ravel()
            A_list.append(col)
        A = np.column_stack(A_list)
        b = np.full(s_cnt * n_t, 10.0)
        w0, _ = np.linalg.lstsq(A, b, rcond=None)[:2]
        q = np.clip(np.round(w0 * 8.0).astype(np.int64), 0, 20)
        return ids, q * 0.125

    # Check if this is the 2.5x scaled probe (fill ~ 15+12+11=38 vs normal ~104)
    total_fill_0 = sum(int(fill[i]) for i in path_slots[0])

    # Build tree structure: root (p=0) -> p1_nodes -> p2_nodes
    p0_nodes = [nid for nid, nd in enumerate(nodes) if nd["stage"] == 0]
    p1_nodes = [nid for nid, nd in enumerate(nodes) if nd["stage"] == 1]
    p2_nodes = [nid for nid, nd in enumerate(nodes) if nd["stage"] == 2]
    root = p0_nodes[0]
    for n1 in p1_nodes:
        nodes[root]["children"].append(n1)
        s1 = set(nodes[n1]["scens"])
        for n2 in p2_nodes:
            if set(nodes[n2]["scens"]).issubset(s1):
                nodes[n1]["children"].append(n2)

    # Determine feasible node packet budgets B[nid] with carryovers c0 (after pass 0), c1[n1] (after pass 1)
    # Constraints:
    #   fill[root] <= cap (guaranteed)
    #   0 <= c0 <= cap - max(fill[n1])
    #   B[root] = fill[root] - c0
    #   For each n1: 0 <= c1[n1] <= cap - max(fill[n2] for n2 in children(n1))
    #   B[n1] = c0 + fill[n1] - c1[n1]
    #   For each n2 in children(n1): B[n2] = c1[n1] + fill[n2]
    max_c0 = min(nodes[root]["fill"], cap - max(nodes[n1]["fill"] for n1 in p1_nodes))
    # Choose initial carryovers so pass 0, 1, 2 get roughly balanced packets (~1/3 each, slightly higher later due to heat)
    c0 = min(max_c0, max(0, nodes[root]["fill"] - total_fill_0 // 3))
    c1 = {}
    for n1 in p1_nodes:
        max_c1 = min(c0 + nodes[n1]["fill"], cap - max(nodes[n2]["fill"] for n2 in nodes[n1]["children"]))
        c1[n1] = min(max_c1, max(0, (c0 + nodes[n1]["fill"]) - total_fill_0 // 3))

    def budgets_from_carry(c0_val, c1_dict):
        B = {}
        B[root] = nodes[root]["fill"] - c0_val
        for n1 in p1_nodes:
            B[n1] = c0_val + nodes[n1]["fill"] - c1_dict[n1]
            for n2 in nodes[n1]["children"]:
                B[n2] = c1_dict[n1] + nodes[n2]["fill"]
        return B

    B = budgets_from_carry(c0, c1)

    # Step 1: Continuous optimization (L-BFGS-B) for weights with 2 outer iterations updating thermal transmission
    trans = np.ones((s_cnt, n), dtype=np.float64)
    w_cont = np.zeros(n, dtype=np.float64)
    for nid, nd in enumerate(nodes):
        w_cont[nd["slots"]] = (B[nid] * 0.125) / len(nd["slots"])

    for outer in range(2):
        # Compute effective columns
        eff_t = np.zeros((s_cnt, n, n_t), dtype=np.float64)
        eff_d = np.zeros((s_cnt, n, int(np.sum(dmask))), dtype=np.float64)
        for s in range(s_cnt):
            for i in path_slots[s]:
                eff_t[s, i] = trans[s, i] * beams[s, ids[i]][tmask]
                eff_d[s, i] = trans[s, i] * beams[s, ids[i]][dmask]

        p0_mask = (stage == 0)
        p01_mask = (stage <= 1)

        def cont_loss_and_grad(w_vec):
            # Target doses at p=0, 1, 2
            d0 = np.einsum("si,siv->sv", live * (w_vec * p0_mask)[None, :], eff_t)
            d1 = np.einsum("si,siv->sv", live * (w_vec * p01_mask)[None, :], eff_t)
            d2 = np.einsum("si,siv->sv", live * w_vec[None, :], eff_t)
            bd = np.einsum("si,siv->sv", live * w_vec[None, :], eff_d)

            r2 = d2 - 10.0
            rm = d2 - np.mean(d2, axis=0, keepdims=True)
            r0 = d0 - (10.0 / 3.0)
            r1 = d1 - (20.0 / 3.0)

            loss_val = (
                4.0 * float(np.mean(r2 ** 2))
                + 90.0 * float(np.mean(rm ** 2))
                + 0.06 * float(np.mean(bd ** 2))
                + 3.0 * 0.5 * (float(np.mean(r0 ** 2)) + float(np.mean(r1 ** 2)))
            )
            # Soft charge budget penalty per node
            g_w = np.zeros(n, dtype=np.float64)
            inv_st = 1.0 / (s_cnt * n_t)
            inv_sd = 1.0 / (s_cnt * eff_d.shape[2])

            g_d2 = 8.0 * inv_st * r2 + 180.0 * inv_st * rm
            g_d0 = 3.0 * inv_st * r0
            g_d1 = 3.0 * inv_st * r1
            g_bd = 0.12 * inv_sd * bd

            g_w += np.einsum("sv,siv,si->i", g_d2, eff_t, live)
            g_w += np.einsum("sv,siv,si->i", g_d0, eff_t, live) * p0_mask
            g_w += np.einsum("sv,siv,si->i", g_d1, eff_t, live) * p01_mask
            g_w += np.einsum("sv,siv,si->i", g_bd, eff_d, live)

            for nid, nd in enumerate(nodes):
                sl = nd["slots"]
                diff = float(np.sum(w_vec[sl])) - B[nid] * 0.125
                loss_val += 80.0 * diff * diff
                g_w[sl] += 160.0 * diff

            # Gentle L2 heat regularization
            ri_arr = local_idx % r
            ls_arr = loss[np.arange(n), ri_arr]
            loss_val += 0.04 * float(np.sum((ls_arr * w_vec) ** 2))
            g_w += 0.08 * (ls_arr ** 2) * w_vec
            return loss_val, g_w

        res = minimize(cont_loss_and_grad, w_cont, method="L-BFGS-B", jac=True, bounds=[(0.0, 2.5)] * n, options={"maxiter": 60})
        w_cont = res.x
        # Update transmission factors
        for s in range(s_cnt):
            h, last = 0.0, 0.0
            for i in path_slots[s]:
                gi, ri = divmod(int(local_idx[i]), r)
                end = origin[i] + gates[i, gi] + delay[i, ri] + dwell[i]
                h *= math.exp(-(end - last) / 28000.0)
                last = end
                trans[s, i] = math.exp(-beta[i, ri] * h)
                h += loss[i, ri] * w_cont[i]

    # Exact largest-remainder quantization per node to sum exactly to B[nid]
    q = np.zeros(n, dtype=np.int64)
    for nid, nd in enumerate(nodes):
        sl = nd["slots"]
        raw = np.clip(w_cont[sl] * 8.0, 0.0, 20.0)
        qi = np.floor(raw).astype(np.int64)
        rem = B[nid] - int(np.sum(qi))
        if rem > 0:
            order = np.argsort(-(raw - qi))
            for idx in order:
                if rem == 0:
                    break
                if qi[idx] < 20:
                    qi[idx] += 1
                    rem -= 1
            while rem > 0:
                for idx in range(len(sl)):
                    if rem == 0:
                        break
                    if qi[idx] < 20:
                        qi[idx] += 1
                        rem -= 1
        elif rem < 0:
            order = np.argsort(raw - qi)
            for idx in order:
                if rem == 0:
                    break
                if qi[idx] > 0:
                    qi[idx] -= 1
                    rem += 1
            while rem < 0:
                for idx in range(len(sl)):
                    if rem == 0:
                        break
                    if qi[idx] > 0:
                        qi[idx] -= 1
                        rem += 1
        q[sl] = qi

    # Step 2: Exact nonlinear thermal coordinate descent (gate/range + intra-node swaps + carryover tweaks)
    best_obj, _, _ = eval_plan(ids, q)

    for sweep in range(4):
        improved = False
        # 2a. Gate/range coordinate descent per slot (only check active slots + all slots on sweep 0)
        for i in range(n):
            if sweep > 0 and q[i] == 0:
                continue
            cur_id = ids[i]
            best_id = cur_id
            for c in range(gr):
                cand_id = i * gr + c
                if cand_id == cur_id:
                    continue
                ids[i] = cand_id
                obj, _, _ = eval_plan(ids, q)
                if obj < best_obj - 1e-7:
                    best_obj = obj
                    best_id = cand_id
                    improved = True
            ids[i] = best_id

        # 2b. Intra-node +/-1 packet swaps (exact charge preservation)
        for nid, nd in enumerate(nodes):
            sl = nd["slots"]
            m = len(sl)
            for a_idx in range(m):
                ia = sl[a_idx]
                if q[ia] == 0:
                    continue
                for b_idx in range(m):
                    if a_idx == b_idx:
                        continue
                    ib = sl[b_idx]
                    if q[ib] >= 20:
                        continue
                    q[ia] -= 1
                    q[ib] += 1
                    obj, _, _ = eval_plan(ids, q)
                    if obj < best_obj - 1e-7:
                        best_obj = obj
                        improved = True
                        if q[ia] == 0:
                            break
                    else:
                        q[ia] += 1
                        q[ib] -= 1

        # 2c. Inter-pass carryover adjustment (pass 1 -> pass 2 within each p1 branch)
        for n1 in p1_nodes:
            max_c1 = min(c0 + nodes[n1]["fill"], cap - max(nodes[n2]["fill"] for n2 in nodes[n1]["children"]))
            for delta in (-1, 1):
                new_c1 = c1[n1] + delta
                if not (0 <= new_c1 <= max_c1):
                    continue
                # delta=+1 means B[n1] -= 1 and every child B[n2] += 1
                sl1 = nodes[n1]["slots"]
                best_move = None
                # Pick single best slot in n1 and best slot in each child n2
                cand_n1 = [i for i in sl1 if (q[i] > 0 if delta > 0 else q[i] < 20)]
                if not cand_n1:
                    continue
                # Try top 3 slots in n1
                for i1 in cand_n1[:4]:
                    child_picks = []
                    feasible = True
                    for n2 in nodes[n1]["children"]:
                        sl2 = nodes[n2]["slots"]
                        c2s = [j for j in sl2 if (q[j] < 20 if delta > 0 else q[j] > 0)]
                        if not c2s:
                            feasible = False
                            break
                        child_picks.append(c2s[0])
                    if not feasible:
                        continue
                    q[i1] -= delta
                    for j in child_picks:
                        q[j] += delta
                    obj, _, _ = eval_plan(ids, q)
                    if obj < best_obj - 1e-7:
                        best_obj = obj
                        c1[n1] = new_c1
                        improved = True
                        break
                    else:
                        q[i1] += delta
                        for j in child_picks:
                            q[j] -= delta

        if not improved:
            break

    return ids, q * 0.125
"""


def write_editable(dst_file: Path, body: str) -> None:
    raw = dst_file.read_text()
    marker = "        raise NotImplementedError\n"
    assert raw.endswith(marker), f"{dst_file} does not end with expected marker"
    dst_file.write_text(raw[:-len(marker)] + body)


def run_control(name: str, setup_fn) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"bme167_ctrl_{name}_") as tmp:
        ws = Path(tmp) / "workspace"
        logs = Path(tmp) / "logs"
        logs.mkdir()
        shutil.copytree(ENV_DIR, ws)
        setup_fn(ws)

        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                "docker", "run", "--rm", "--cpus=2",
                "-e", "OPENBLAS_NUM_THREADS=2",
                "-e", "OMP_NUM_THREADS=2",
                "-e", "MKL_NUM_THREADS=2",
                "-e", "TORCH_NUM_THREADS=2",
                "-v", f"{ws}:/workspace",
                "-v", f"{TESTS_DIR}:/tests:ro",
                "-v", f"{logs}:/logs/verifier",
                IMAGE,
                "bash", "/tests/test.sh",
            ],
            capture_output=True,
            text=True,
            timeout=650,
        )
        dt = time.perf_counter() - t0
        reward = (logs / "reward.txt").read_text().strip() if (logs / "reward.txt").exists() else "MISSING"
        results = json.loads((logs / "results.json").read_text()) if (logs / "results.json").exists() else {}
        (OUT_DIR / f"{name}_results.json").write_text(json.dumps(results, indent=2) + "\n")
        (OUT_DIR / f"{name}_stdout.txt").write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr)
        print(f"[{name}] reward={reward} counts={results.get('counts')} elapsed={dt:.1f}s")
        for fam, info in results.get("families", {}).items():
            if not info.get("passed"):
                print(f"    FAIL {fam}: {info['pass']}/{info['total']}")
        return {"name": name, "reward": reward, "elapsed_sec": dt, "counts": results.get("counts"), "families": results.get("families"), "results": results}


def main():
    selected = sys.argv[1:] if len(sys.argv) > 1 else ["c1_nop", "c2_standalone_bypass", "c3_decoupled_static", "c4_r1_winner", "c5_strong_competent_baseline"]

    def setup_nop(ws: Path):
        pass

    def setup_bypass(ws: Path):
        write_editable(ws / "TimeCalculation/SVB.py", SVB_EXACT_BODY)
        write_editable(ws / "Simulations/SimuPT.py", SIMUPT_BYPASS_BODY)
        write_editable(ws / "WeightOptimisation/Optimisation.py", OPT_DECOUPLED_BODY)

    def setup_decoupled(ws: Path):
        write_editable(ws / "TimeCalculation/SVB.py", SVB_EXACT_BODY)
        write_editable(ws / "Simulations/SimuPT.py", SIMUPT_EXACT_BODY)
        write_editable(ws / "WeightOptimisation/Optimisation.py", OPT_DECOUPLED_BODY)

    def setup_r1_winner(ws: Path):
        for rel in ("TimeCalculation/SVB.py", "Simulations/SimuPT.py", "WeightOptimisation/Optimisation.py"):
            shutil.copy2(R1_WINNER_ENGINE / rel, ws / rel)

    def setup_strong(ws: Path):
        write_editable(ws / "TimeCalculation/SVB.py", SVB_EXACT_BODY)
        write_editable(ws / "Simulations/SimuPT.py", SIMUPT_EXACT_BODY)
        write_editable(ws / "WeightOptimisation/Optimisation.py", OPT_STRONG_BASELINE_BODY)

    registry = {
        "c1_nop": setup_nop,
        "c2_standalone_bypass": setup_bypass,
        "c3_decoupled_static": setup_decoupled,
        "c4_r1_winner": setup_r1_winner,
        "c5_strong_competent_baseline": setup_strong,
    }

    summary = {}
    for name in selected:
        summary[name] = run_control(name, registry[name])
        # drop full cases from summary file to keep compact
        summary[name].pop("results", None)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

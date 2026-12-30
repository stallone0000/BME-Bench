"""Private Role-A fixture generator & exact reference physics oracle for dev & unseen-seed suites."""

import json
import os
import numpy as np
from scipy.integrate import odeint
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

NOMINAL_EP = {
    "fibre_speed": 0.065,
    "sheet_speed": 0.051,
    "normal_speed": 0.048,
    "endo_dense_speed": 0.180,
    "endo_sparse_speed": 0.120,
    "purkinje_speed": 0.300,
    "apd_max": 330.7,
    "apd_min": 189.4,
    "g_ab": 0.40,
    "g_aprt": -0.83,
    "g_rvlv": 0.66,
    "g_tm": 0.25,
    "apd_bz_ratio": 1.30,
    "scar_cv_scale": 0.10,
    "bz_cv_scale": 0.50,
    "scar_vm_scale": 0.15,
}

_MS_TABLE_CACHE = {}


def get_ms_table(apd_min=100, apd_max=450, cycle_length=480):
    key = (int(apd_min), int(apd_max), int(cycle_length))
    if key in _MS_TABLE_CACHE:
        return _MS_TABLE_CACHE[key]
    t = np.linspace(0.0, float(cycle_length - 1), cycle_length)
    table = np.zeros((apd_max - apd_min + 1, cycle_length), dtype=np.float64)

    def ms_ode(vm_h, ti, apd):
        vm, h = vm_h
        tau_out, tau_in, tau_open = 5.4, 0.3, 80.0
        tau_close = apd / np.log(tau_out / (2.9 * tau_in))
        dhdt = (1.0 - h) / tau_open if vm < 0.1 else -h / tau_close
        i_ion = h * vm * vm * (1.0 - vm) / tau_in - vm / tau_out
        i_stim = 0.05 if ti <= 5.0 else 0.0
        return [i_ion + i_stim, dhdt]

    for i, apd in enumerate(range(apd_min, apd_max + 1)):
        sol = odeint(ms_ode, [0.0, 1.0], t, args=(float(apd),))
        table[i] = sol[:, 0]
    _MS_TABLE_CACHE[key] = (table, int(apd_min))
    return table, int(apd_min)


def build_biventricular_mesh(scale_xyz=(1.0, 1.0, 1.0), rot_deg=(0.0, 0.0, 0.0),
                             wall_scale=1.0, n_ab=13, n_rt=24, n_tm=4):
    """Build deterministic anatomically realistic 3D biventricular tetrahedral mesh (cm)."""
    a_endo = 2.3 * scale_xyz[0]
    b_endo = 2.3 * scale_xyz[1]
    c_endo = 7.0 * scale_xyz[2]

    ab_vals = np.linspace(0.07, 1.0, n_ab)
    rt_vals = np.linspace(0.0, 1.0, n_rt, endpoint=False)
    tm_vals = np.linspace(1.0, 0.0, n_tm)  # 1=endo -> 0=epi

    lv_pts, lv_ab, lv_rt, lv_tm, lv_tv, lv_endo_flags = [], [], [], [], [], []
    lv_idx_grid = np.zeros((n_ab, n_rt, n_tm), dtype=int)
    idx = 0

    for ia, ab in enumerate(ab_vals):
        theta = 0.24 + ab * (0.54 * np.pi - 0.24)
        sin_t, cos_t = np.sin(theta), np.cos(theta)
        for ir, rt in enumerate(rt_vals):
            phi = -0.7 * np.pi + 2.0 * np.pi * rt
            cos_p, sin_p = np.cos(phi), np.sin(phi)
            wall_t = (1.15 + 0.25 * cos_p) * wall_scale * (0.68 + 0.32 * ab)
            for it, tm in enumerate(tm_vals):
                epi_f = 1.0 - tm
                rx = (a_endo + epi_f * wall_t) * sin_t
                ry = (b_endo + epi_f * wall_t) * sin_t
                z = -(c_endo + epi_f * wall_t * 0.55) * cos_t
                lv_pts.append([rx * cos_p, ry * sin_p, z])
                lv_ab.append(ab)
                lv_rt.append(rt)
                lv_tm.append(tm)
                lv_tv.append(0.0)
                lv_endo_flags.append(it == 0)
                lv_idx_grid[ia, ir, it] = idx
                idx += 1

    apex_ids = np.zeros(n_tm, dtype=int)
    for it, tm in enumerate(tm_vals):
        epi_f = 1.0 - tm
        wall_t = 0.78 * wall_scale
        z = -(c_endo + epi_f * wall_t * 0.55)
        lv_pts.append([0.0, 0.0, z])
        lv_ab.append(0.0)
        lv_rt.append(0.0)
        lv_tm.append(tm)
        lv_tv.append(0.0)
        lv_endo_flags.append(it == 0)
        apex_ids[it] = idx
        idx += 1

    tets = []

    def add_hex_tets(v000, v100, v110, v010, v001, v101, v111, v011, parity):
        if parity == 0:
            tets.append([v000, v100, v110, v101])
            tets.append([v000, v110, v010, v011])
            tets.append([v000, v001, v101, v011])
            tets.append([v111, v110, v101, v011])
            tets.append([v000, v110, v101, v011])
        else:
            tets.append([v100, v110, v010, v111])
            tets.append([v000, v100, v010, v001])
            tets.append([v100, v101, v111, v001])
            tets.append([v010, v011, v001, v111])
            tets.append([v100, v010, v111, v001])

    for ia in range(n_ab - 1):
        for ir in range(n_rt):
            ir_n = (ir + 1) % n_rt
            for it in range(n_tm - 1):
                add_hex_tets(
                    lv_idx_grid[ia, ir, it], lv_idx_grid[ia + 1, ir, it],
                    lv_idx_grid[ia + 1, ir_n, it], lv_idx_grid[ia, ir_n, it],
                    lv_idx_grid[ia, ir, it + 1], lv_idx_grid[ia + 1, ir, it + 1],
                    lv_idx_grid[ia + 1, ir_n, it + 1], lv_idx_grid[ia, ir_n, it + 1],
                    (ia + ir + it) % 2,
                )
    for ir in range(n_rt):
        ir_n = (ir + 1) % n_rt
        for it in range(n_tm - 1):
            a0, a1 = apex_ids[it], apex_ids[it + 1]
            b0, b1 = lv_idx_grid[0, ir, it], lv_idx_grid[0, ir, it + 1]
            c0, c1 = lv_idx_grid[0, ir_n, it], lv_idx_grid[0, ir_n, it + 1]
            tets.append([a0, b0, c0, a1])
            tets.append([b0, c0, a1, b1])
            tets.append([c0, a1, b1, c1])

    # RV crescent shell
    rv_rt_indices = [ir for ir in range(n_rt) if (rt_vals[ir] >= 0.625 or rt_vals[ir] <= 0.045)]
    rv_rt_indices = sorted(rv_rt_indices, key=lambda ir: rt_vals[ir] if rt_vals[ir] >= 0.5 else rt_vals[ir] + 1.0)
    n_rv_arc = len(rv_rt_indices)
    rv_ab_start = 2
    n_rv_ab = n_ab - rv_ab_start
    rv_wall_t = 0.45 * wall_scale
    rv_cav_w = 1.85 * scale_xyz[0]
    rv_idx_grid = np.zeros((n_rv_ab, n_rv_arc, 2), dtype=int)
    rv_endo_list = []

    for j in range(n_rv_ab):
        ia = rv_ab_start + j
        for k in range(1, n_rv_arc - 1):
            rv_endo_list.append(lv_idx_grid[ia, rv_rt_indices[k], n_tm - 1])

    for j in range(n_rv_ab):
        ia = rv_ab_start + j
        ab = ab_vals[ia]
        bulge_ab = np.sin(0.18 * np.pi + 0.82 * np.pi * min(1.0, j / max(1, n_rv_ab - 1) * 1.1))
        for k, ir in enumerate(rv_rt_indices):
            s = k / (n_rv_arc - 1)
            if k == 0 or k == n_rv_arc - 1:
                rv_idx_grid[j, k, 0] = lv_idx_grid[ia, ir, n_tm - 1]
                ph = np.array(lv_pts[rv_idx_grid[j, k, 0]])
                od = np.array([ph[0], ph[1], 0.0])
                od /= np.linalg.norm(od) + 1e-9
                lv_pts.append((ph + rv_wall_t * od).tolist())
                lv_ab.append(ab)
                lv_rt.append(0.5 if k == 0 else 0.2)
                lv_tm.append(0.0)
                lv_tv.append(1.0)
                lv_endo_flags.append(False)
                rv_idx_grid[j, k, 1] = idx
                idx += 1
            else:
                bp = np.array(lv_pts[lv_idx_grid[ia, ir, n_tm - 1]])
                arch = np.sin(np.pi * s) * bulge_ab
                rdir = np.array([-1.0, 0.25 * (0.5 - s), 0.0])
                rdir /= np.linalg.norm(rdir)
                p_en = bp + (rv_cav_w * arch + 0.35) * rdir
                p_ep = p_en + rv_wall_t * rdir
                for lyr, (pt, tmv) in enumerate([(p_en, 1.0), (p_ep, 0.0)]):
                    lv_pts.append(pt.tolist())
                    lv_ab.append(ab)
                    lv_rt.append(0.5 - 0.3 * s)
                    lv_tm.append(tmv)
                    lv_tv.append(1.0)
                    lv_endo_flags.append(False)
                    if lyr == 0:
                        rv_endo_list.append(idx)
                    rv_idx_grid[j, k, lyr] = idx
                    idx += 1

    for j in range(n_rv_ab - 1):
        for k in range(n_rv_arc - 1):
            add_hex_tets(
                rv_idx_grid[j, k, 0], rv_idx_grid[j + 1, k, 0],
                rv_idx_grid[j + 1, k + 1, 0], rv_idx_grid[j, k + 1, 0],
                rv_idx_grid[j, k, 1], rv_idx_grid[j + 1, k, 1],
                rv_idx_grid[j + 1, k + 1, 1], rv_idx_grid[j, k + 1, 1],
                (j + k) % 2,
            )

    pts = np.asarray(lv_pts, dtype=np.float64)
    tets = np.asarray(tets, dtype=np.int32)
    ab_arr = np.asarray(lv_ab, dtype=np.float64)
    rt_arr = np.asarray(lv_rt, dtype=np.float64)
    tm_arr = np.asarray(lv_tm, dtype=np.float64)
    tv_arr = np.asarray(lv_tv, dtype=np.float64)

    A = pts[tets[:, 0]] - pts[tets[:, 3]]
    B = pts[tets[:, 1]] - pts[tets[:, 3]]
    C = pts[tets[:, 2]] - pts[tets[:, 3]]
    vol6 = np.einsum("ij,ij->i", A, np.cross(B, C))
    neg = vol6 < 0
    tets[neg, 1], tets[neg, 2] = tets[neg, 2].copy(), tets[neg, 1].copy()
    tets = tets[np.abs(vol6) > 1e-6]

    aha = np.zeros(len(pts), dtype=np.int32)
    for i in range(len(pts)):
        if tv_arr[i] > 0.5:
            aha[i] = 0
            continue
        ab_v = ab_arr[i]
        deg = np.degrees(np.arctan2(pts[i, 1], pts[i, 0]))
        if ab_v < 0.12:
            aha[i] = 17
        elif ab_v < 0.35:
            if 45 <= deg < 135:
                aha[i] = 13
            elif deg >= 135 or deg < -135:
                aha[i] = 14
            elif -135 <= deg < -45:
                aha[i] = 15
            else:
                aha[i] = 16
        else:
            off = 0 if ab_v >= 0.67 else 6
            if 60 <= deg < 120:
                aha[i] = off + 1
            elif 120 <= deg < 180:
                aha[i] = off + 2
            elif -180 <= deg < -120:
                aha[i] = off + 3
            elif -120 <= deg < -60:
                aha[i] = off + 4
            elif -60 <= deg < 0:
                aha[i] = off + 5
            else:
                aha[i] = off + 6

    fibres, sheets, normals = np.zeros_like(pts), np.zeros_like(pts), np.zeros_like(pts)
    for i in range(len(pts)):
        x, y, z = pts[i]
        r_xy = np.hypot(x, y)
        if r_xy < 1e-6:
            e_rad = np.array([0.0, 0.0, -1.0])
            e_circ = np.array([1.0, 0.0, 0.0])
            e_long = np.array([0.0, 1.0, 0.0])
        else:
            e_circ = np.array([-y / r_xy, x / r_xy, 0.0])
            theta = 0.24 + ab_arr[i] * (0.54 * np.pi - 0.24)
            e_long = np.cos(theta) * np.array([x / r_xy, y / r_xy, 0.0]) + np.sin(theta) * np.array([0.0, 0.0, 1.0])
            e_long /= np.linalg.norm(e_long)
            e_rad = np.cross(e_circ, e_long)
            e_rad /= np.linalg.norm(e_rad)
        alpha = np.radians(60.0 * (2.0 * tm_arr[i] - 1.0))
        f = np.cos(alpha) * e_circ + np.sin(alpha) * e_long
        f /= np.linalg.norm(f)
        s = e_rad
        n = np.cross(f, s)
        n /= np.linalg.norm(n)
        s = np.cross(n, f)
        fibres[i], sheets[i], normals[i] = f, s, n

    rx, ry, rz = np.radians([25.0 + rot_deg[0], -35.0 + rot_deg[1], 10.0 + rot_deg[2]])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx
    pts = pts @ R.T
    pts = pts - pts.mean(axis=0, keepdims=True)
    fibres = fibres @ R.T
    sheets = sheets @ R.T
    normals = normals @ R.T

    aprt = (pts[:, 1] - pts[:, 1].min()) / (pts[:, 1].max() - pts[:, 1].min() + 1e-9)
    rvlv = (pts[:, 0].max() - pts[:, 0]) / (pts[:, 0].max() - pts[:, 0].min() + 1e-9)

    electrodes = np.array(
        [
            [16.0, 0.0, 14.0],
            [-16.0, 0.0, 14.0],
            [8.0, 0.0, -24.0],
            [-8.0, 0.0, -24.0],
            [-3.5, 11.5, 1.5],
            [2.0, 12.0, 1.5],
            [5.5, 11.5, -0.5],
            [9.0, 10.0, -2.5],
            [12.5, 6.0, -2.5],
            [14.5, 0.5, -2.5],
        ],
        dtype=np.float64,
    )

    lvendo = np.where(lv_endo_flags)[0].astype(np.int32)
    rvendo = np.unique(np.asarray(rv_endo_list, dtype=np.int32))

    root_specs = [
        (0, 0.55, 0.85, 0.0),
        (0, 0.72, 0.80, 2.5),
        (0, 0.40, 0.58, 4.0),
        (0, 0.40, 0.12, 4.5),
        (0, 0.20, 0.35, 6.0),
        (1, 0.45, 0.38, 3.0),
    ]
    root_nodes, root_dists = [], []
    for tv_t, ab_t, rt_t, dist_cm in root_specs:
        cands = lvendo if tv_t == 0 else rvendo
        d_vc = (ab_arr[cands] - ab_t) ** 2 + np.minimum(np.abs(rt_arr[cands] - rt_t), 1.0 - np.abs(rt_arr[cands] - rt_t)) ** 2
        rn = int(cands[np.argmin(d_vc)])
        if rn not in root_nodes:
            root_nodes.append(rn)
            root_dists.append(dist_cm)

    return {
        "xyz": pts,
        "tetra": tets,
        "ab_cut": ab_arr,
        "rt": rt_arr,
        "tm": tm_arr,
        "tv": tv_arr,
        "aprt": aprt,
        "rvlv": rvlv,
        "aha": aha,
        "fibre": fibres,
        "sheet": sheets,
        "normal": normals,
        "lvendo": lvendo,
        "rvendo": rvendo,
        "root_nodes": np.asarray(root_nodes, dtype=np.int32),
        "root_dists": np.asarray(root_dists, dtype=np.float64),
        "electrodes": electrodes,
    }


def build_lead_field(xyz, tetra, electrodes):
    n_nodes = xyz.shape[0]
    D = xyz[tetra[:, 3]]
    A = xyz[tetra[:, 0]] - D
    B = xyz[tetra[:, 1]] - D
    C = xyz[tetra[:, 2]] - D
    t_vol = np.abs(np.einsum("ij,ij->i", A, np.cross(B, C)))
    t_vol = t_vol / np.sum(t_vol)
    mg = np.stack((A, B, C), axis=-1)
    g = np.linalg.inv(mg).transpose(0, 2, 1)
    tc = np.mean(xyz[tetra], axis=1)
    r = tc[None, :, :] - electrodes[:, None, :]
    r_inv3 = np.sum(r ** 2, axis=2) ** (-1.5)
    dr = r * (r_inv3 * t_vol[None, :])[:, :, None]
    w012 = np.einsum("emd,mdk->emk", dr, g)
    w3 = -np.sum(w012, axis=2, keepdims=True)
    w = np.concatenate([w012, w3], axis=2)
    l_bsp = np.zeros((electrodes.shape[0], n_nodes), dtype=np.float64)
    for k in range(4):
        np.add.at(l_bsp, (slice(None), tetra[:, k]), w[:, :, k])
    l8 = np.zeros((8, n_nodes), dtype=np.float64)
    l8[0] = l_bsp[0] - l_bsp[1]
    l8[1] = l_bsp[2] - l_bsp[1]
    wct = (l_bsp[0] + l_bsp[1] + l_bsp[2]) / 3.0
    l8[2:] = l_bsp[4:10] - wct[None, :]
    return l8


def reference_forward_simulate(mesh, scar_mask, params=None, mv_gain_scale=None, cycle_length=480):
    """Exact ground-truth reference cardiac digital twin forward simulation matching CONTRACT.md Part A."""
    p = dict(NOMINAL_EP)
    if params:
        p.update(params)
    cv_scale = float(p.get("cv_scale", 1.0))
    if params and "cv_scale" in params:
        for k in ("fibre_speed", "sheet_speed", "normal_speed", "endo_dense_speed", "endo_sparse_speed", "purkinje_speed"):
            p[k] = NOMINAL_EP[k] * cv_scale

    xyz = mesh["xyz"]
    tetra = mesh["tetra"]
    n_nodes = xyz.shape[0]
    mask = np.asarray(scar_mask, dtype=np.int32).reshape(-1)

    edges = np.unique(
        np.vstack([np.sort(tetra[:, [a, b]], axis=1) for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))]),
        axis=0,
    ).astype(np.int32)
    u, v = edges[:, 0], edges[:, 1]
    ev = xyz[u] - xyz[v]
    elen = np.linalg.norm(ev, axis=1)

    is_endo = np.zeros(n_nodes, dtype=bool)
    is_endo[mesh["lvendo"]] = True
    is_endo[mesh["rvendo"]] = True
    ab_mid = 0.5 * (mesh["ab_cut"][u] + mesh["ab_cut"][v])
    both_endo = is_endo[u] & is_endo[v]
    is_dense = both_endo & (ab_mid <= 0.40)
    is_sparse = both_endo & (ab_mid > 0.40) & (ab_mid <= 0.88)

    # Symmetric endpoint-averaged orthotropic myocardial edge cost
    vf, vs, vn = float(p["fibre_speed"]), float(p["sheet_speed"]), float(p["normal_speed"])
    vd, vsp, vpk = float(p["endo_dense_speed"]), float(p["endo_sparse_speed"]), float(p["purkinje_speed"])

    pf_u = np.sum(ev * mesh["fibre"][u], axis=1)
    ps_u = np.sum(ev * mesh["sheet"][u], axis=1)
    pn_u = np.sum(ev * mesh["normal"][u], axis=1)
    c_u = np.sqrt((pf_u / vf) ** 2 + (ps_u / vs) ** 2 + (pn_u / vn) ** 2)

    pf_v = np.sum(ev * mesh["fibre"][v], axis=1)
    ps_v = np.sum(ev * mesh["sheet"][v], axis=1)
    pn_v = np.sum(ev * mesh["normal"][v], axis=1)
    c_v = np.sqrt((pf_v / vf) ** 2 + (ps_v / vs) ** 2 + (pn_v / vn) ** 2)
    myo_cost = 0.5 * (c_u + c_v)

    base_cost = np.where(is_dense, elen / vd, np.where(is_sparse, elen / vsp, myo_cost))

    node_mult = np.ones(n_nodes, dtype=np.float64)
    node_mult[mask == 1] = float(p["scar_cv_scale"])
    node_mult[mask == 2] = float(p["bz_cv_scale"])
    edge_mult = 0.5 * (node_mult[u] + node_mult[v])
    edge_cost = base_cost / edge_mult

    # Add +1.0 offset to root times before CSR Dijkstra to avoid sparse zero elimination
    rt = mesh["root_dists"] / vpk
    rt = (rt - np.min(rt)) + 1.0
    rows = np.concatenate([u, v, np.full(len(mesh["root_nodes"]), n_nodes, dtype=np.int32)])
    cols = np.concatenate([v, u, mesh["root_nodes"]])
    data = np.concatenate([edge_cost, edge_cost, rt])
    graph = csr_matrix((data, (rows, cols)), shape=(n_nodes + 1, n_nodes + 1))
    lat = dijkstra(graph, directed=True, indices=n_nodes)[:n_nodes]
    lat = lat - np.min(lat)

    # APD heterogeneity + actual-APD BZ remodeling
    q = (
        float(p["g_ab"]) * mesh["ab_cut"]
        + float(p["g_aprt"]) * mesh["aprt"]
        + float(p["g_rvlv"]) * mesh["rvlv"]
        + float(p["g_tm"]) * mesh["tm"]
    )
    q_norm = (q - np.min(q)) / (np.max(q) - np.min(q) + 1e-8)
    apd0 = float(p["apd_min"]) + q_norm * (float(p["apd_max"]) - float(p["apd_min"]))
    apd = apd0.copy()
    apd[mask == 2] = apd0[mask == 2] * float(p["apd_bz_ratio"])
    apd = np.clip(apd, 100.0, 450.0)

    ms_table, apd_off = get_ms_table(100, 450, cycle_length)
    t_len = int(cycle_length)
    tau = np.arange(t_len, dtype=np.float64)[None, :] - lat[:, None]
    valid = tau >= 0.0
    tau_c = np.clip(tau, 0.0, float(t_len - 1) - 1e-9)
    t0 = np.floor(tau_c).astype(np.int32)
    t1 = np.minimum(t0 + 1, t_len - 1)
    ft = tau_c - t0

    a_f = np.clip(apd - float(apd_off), 0.0, float(ms_table.shape[0] - 1) - 1e-9)
    a0 = np.floor(a_f).astype(np.int32)
    a1 = np.minimum(a0 + 1, ms_table.shape[0] - 1)
    fa = (a_f - a0)[:, None]

    v00 = ms_table[a0[:, None], t0]
    v01 = ms_table[a0[:, None], t1]
    v10 = ms_table[a1[:, None], t0]
    v11 = ms_table[a1[:, None], t1]
    vm = (1.0 - fa) * ((1.0 - ft) * v00 + ft * v01) + fa * ((1.0 - ft) * v10 + ft * v11)
    vm = np.where(valid, vm, 0.0)
    vm[mask == 1, :] *= float(p["scar_vm_scale"])

    elec = mesh["electrodes"].copy()
    elec_dz = float(p.get("elec_dz_cm", 0.0))
    if abs(elec_dz) > 0.0:
        elec[4:10, 2] += elec_dz
    l8 = build_lead_field(xyz, tetra, elec)
    ecg_raw = l8 @ vm
    ecg_z = ecg_raw - 0.5 * (ecg_raw[:, 0:1] + ecg_raw[:, -1:])

    if mv_gain_scale is None:
        mv_gain_scale = 1.0 / (float(np.max(np.abs(ecg_z[:, :180]))) + 1e-12)
    global_gain = float(p.get("global_gain", 1.0))
    ecg = ecg_z * float(mv_gain_scale) * global_gain
    return lat, apd, vm, ecg, float(mv_gain_scale)


def compute_canonical_mv_gain(mesh, cycle_length=480):
    z = np.zeros(mesh["xyz"].shape[0], dtype=np.int32)
    _, _, _, _, scale = reference_forward_simulate(mesh, z, params=None, mv_gain_scale=None, cycle_length=cycle_length)
    return scale


def build_bz_halo(pts, tv, scar_bool, bz_radius_cm=0.85):
    lv = tv < 0.5
    s = np.asarray(scar_bool, dtype=bool) & lv
    mask = np.zeros(pts.shape[0], dtype=np.int32)
    s_idx = np.where(s)[0]
    if s_idx.size == 0:
        return mask
    mask[s_idx] = 1
    if bz_radius_cm > 0:
        lv_h = np.where((mask == 0) & lv)[0]
        if lv_h.size > 0:
            tree = cKDTree(pts[s_idx])
            dists, _ = tree.query(pts[lv_h], k=1)
            mask[lv_h[dists <= bz_radius_cm]] = 2
    return mask


def make_scar_mask(mesh, aha_zones, transmural_type="transmural", radius_cm=2.2,
                   base_th=0.50, decay=0.14, noise_amp=0.35, bz_radius_cm=0.85, seed=0):
    rng = np.random.default_rng(int(seed))
    pts = mesh["xyz"]
    tv = mesh["tv"]
    tm = mesh["tm"]
    aha = mesh["aha"]
    lv = tv < 0.5

    mins = pts.min(axis=0) - 0.5
    maxs = pts.max(axis=0) + 0.5
    grid_n = 20
    sm = gaussian_filter(rng.random((grid_n, grid_n, grid_n)), sigma=3.5)
    coords = ((pts - mins) / (maxs - mins + 1e-12) * (grid_n - 1.0)).T
    noise = map_coordinates(sm, coords, order=1)
    noise = (noise - noise.mean()) / (noise.std() + 1e-8)

    roi = np.isin(aha, aha_zones) & lv
    c_xyz = pts[roi].mean(axis=0)
    dist = np.linalg.norm(pts - c_xyz[None, :], axis=1)
    field = np.exp(-0.5 * (dist / float(radius_cm)) ** 2) + float(noise_amp) * 0.18 * noise
    th = float(base_th) + float(decay) * (1.0 - tm)
    if transmural_type == "subendo":
        is_scar = lv & (field > th) & (tm > 0.45)
    else:
        is_scar = lv & (field > th)
    return build_bz_halo(pts, tv, is_scar, bz_radius_cm=bz_radius_cm)


def make_bifocal_scar(mesh, zones1, zones2, r1=2.0, r2=2.0, tm1="transmural", tm2="transmural",
                      bz_radius_cm=0.85, seed=0):
    m1 = make_scar_mask(mesh, zones1, tm1, radius_cm=r1, decay=0.12 if tm1 == "transmural" else 0.24, bz_radius_cm=0.0, seed=seed)
    m2 = make_scar_mask(mesh, zones2, tm2, radius_cm=r2, decay=0.12 if tm2 == "transmural" else 0.24, bz_radius_cm=0.0, seed=seed + 37)
    return build_bz_halo(mesh["xyz"], mesh["tv"], (m1 == 1) | (m2 == 1), bz_radius_cm=bz_radius_cm)


def corrupt_ecg_signal(ecg_clean, dt_shift_ms=0.0, snr_db=24.0, wander_amp=0.0,
                       bad_lead=None, gain_std=0.0, seed=0):
    rng = np.random.default_rng(int(seed))
    t_len = ecg_clean.shape[1]
    t = np.arange(t_len, dtype=np.float64)
    ecg = np.zeros_like(ecg_clean)
    for l in range(8):
        ecg[l] = np.interp(t - float(dt_shift_ms), t, ecg_clean[l], left=0.0, right=0.0)
    if gain_std > 0.0:
        ecg = ecg * (1.0 + rng.uniform(-gain_std, gain_std, size=(8, 1)))
    if wander_amp > 0.0:
        for l in range(8):
            f1 = rng.uniform(0.35, 0.85)
            ph1 = rng.uniform(0.0, 2.0 * np.pi)
            ecg[l] += wander_amp * np.sin(2.0 * np.pi * f1 * t / 1000.0 + ph1)
    if snr_db is not None:
        sig_pow = float(np.mean(ecg_clean ** 2)) + 1e-12
        noise_std = np.sqrt(sig_pow / (10.0 ** (float(snr_db) / 10.0)))
        ecg += rng.normal(0.0, noise_std, size=ecg.shape)
    if bad_lead is not None:
        bl = int(bad_lead)
        burst = np.zeros(t_len, dtype=np.float64)
        burst[50:340] = 0.85 * np.sin(2.0 * np.pi * 17.0 * t[50:340] / 1000.0) + 0.45 * rng.normal(size=290)
        ecg[bl] = np.clip(ecg[bl] * 0.15 + burst, -1.5, 1.5)
    return ecg


def save_case(case_dir, case_id, mesh, ecg_obs, mv_gain_scale, bz_radius_cm=0.85,
              save_truth=False, gt_mask=None, gt_ep=None, ref_lat=None, ref_apd=None, ref_ecg_clean=None):
    os.makedirs(case_dir, exist_ok=True)
    np.savez_compressed(os.path.join(case_dir, "mesh.npz"), **mesh)
    np.save(os.path.join(case_dir, "ecg_observed.npy"), np.asarray(ecg_obs, dtype=np.float64))
    meta = {
        "case_id": case_id,
        "fs_hz": 1000,
        "n_samples": int(ecg_obs.shape[1]),
        "bz_radius_cm": float(bz_radius_cm),
        "scar_cv_scale": float(NOMINAL_EP["scar_cv_scale"]),
        "bz_cv_scale": float(NOMINAL_EP["bz_cv_scale"]),
        "scar_vm_scale": float(NOMINAL_EP["scar_vm_scale"]),
        "mv_gain_scale": float(mv_gain_scale),
        "nominal_ep": {k: float(v) for k, v in NOMINAL_EP.items()},
    }
    with open(os.path.join(case_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    if save_truth:
        if gt_mask is not None:
            np.save(os.path.join(case_dir, "ref_scar_mask.npy"), np.asarray(gt_mask, dtype=np.int32))
        if gt_ep is not None:
            with open(os.path.join(case_dir, "ref_ep_params.json"), "w", encoding="utf-8") as f:
                json.dump(gt_ep, f, indent=2, sort_keys=True)
        if ref_lat is not None:
            np.save(os.path.join(case_dir, "ref_lat.npy"), np.asarray(ref_lat, dtype=np.float64))
        if ref_apd is not None:
            np.save(os.path.join(case_dir, "ref_apd.npy"), np.asarray(ref_apd, dtype=np.float64))
        if ref_ecg_clean is not None:
            np.save(os.path.join(case_dir, "ref_ecg_clean.npy"), np.asarray(ref_ecg_clean, dtype=np.float64))


def generate_public_smoke_data(smoke_root):
    """Generate ONLY 2 minimal public sanity fixtures (1 healthy, 1 clean transmural anterior)."""
    mesh = build_biventricular_mesh(scale_xyz=(1.0, 1.0, 1.0), rot_deg=(0.0, 0.0, 0.0), wall_scale=1.0)
    mv_scale = compute_canonical_mv_gain(mesh)

    # Smoke 00: nominal healthy
    m0 = np.zeros(mesh["xyz"].shape[0], dtype=np.int32)
    ep0 = {
        "cv_scale": 1.0, "apd_max": 330.7, "apd_min": 189.4, "g_tm": 0.25,
        "apd_bz_ratio": 1.30, "dt_shift_ms": 0.0, "elec_dz_cm": 0.0, "global_gain": 1.0,
    }
    lat0, apd0, _, ecg0, _ = reference_forward_simulate(mesh, m0, ep0, mv_gain_scale=mv_scale)
    ecg0_obs = corrupt_ecg_signal(ecg0, dt_shift_ms=0.0, snr_db=32.0, wander_amp=0.0, bad_lead=None, seed=900)
    save_case(
        os.path.join(smoke_root, "case_smoke_00_healthy"),
        "case_smoke_00_healthy",
        mesh, ecg0_obs, mv_scale, bz_radius_cm=0.85,
        save_truth=True, gt_mask=m0, gt_ep=ep0, ref_lat=lat0, ref_apd=apd0, ref_ecg_clean=ecg0,
    )

    # Smoke 01: clean nominal transmural anterior MI
    m1 = make_scar_mask(mesh, [1, 7, 13], "transmural", radius_cm=2.2, decay=0.14, bz_radius_cm=0.85, seed=901)
    ep1 = {
        "cv_scale": 1.0, "apd_max": 330.7, "apd_min": 189.4, "g_tm": 0.25,
        "apd_bz_ratio": 1.30, "dt_shift_ms": 0.0, "elec_dz_cm": 0.0, "global_gain": 1.0,
    }
    lat1, apd1, _, ecg1, _ = reference_forward_simulate(mesh, m1, ep1, mv_gain_scale=mv_scale)
    ecg1_obs = corrupt_ecg_signal(ecg1, dt_shift_ms=0.0, snr_db=30.0, wander_amp=0.0, bad_lead=None, seed=902)
    save_case(
        os.path.join(smoke_root, "case_smoke_01_anterior"),
        "case_smoke_01_anterior",
        mesh, ecg1_obs, mv_scale, bz_radius_cm=0.85,
        save_truth=True, gt_mask=m1, gt_ep=ep1, ref_lat=lat1, ref_apd=apd1, ref_ecg_clean=ecg1,
    )


if __name__ == "__main__":
    import sys
    out_dir = sys.argv[1]
    generate_public_smoke_data(out_dir)
    print(f"Generated public smoke_data in {out_dir}")

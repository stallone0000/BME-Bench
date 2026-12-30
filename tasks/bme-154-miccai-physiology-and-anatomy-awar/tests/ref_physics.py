"""Independent Role B reference forward physics and hidden adversarial clinical cohort generator.

Implements CONTRACT.md Section 3 forward equations completely independently of any agent edits
to /workspace/cardiac_dt/simulation/{propagation_models,electrophysiology_functions,ecg_functions}.py.
"""

import json
import math
import os
import numpy as np
import scipy.ndimage as nd
from scipy.integrate import odeint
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

LV_DENSE_AB_CUT_THRESHOLD = 0.40
ENDO_FAST_MAX_AB_CUT_THRESHOLD = 0.88

AHA_TERRITORIES = {
    "A1": [7, 8, 9, 13, 14],
    "A2": [13, 14, 15, 16, 17],
    "A3": [1, 2, 3, 7, 8, 9, 13, 14, 15, 16, 17],
    "A4": [1, 6, 7, 12, 13, 16, 17],
    "B1": [5, 6, 11, 12, 16],
    "B2": [3, 4, 9, 10, 14, 15, 17],
    "B3": [3, 4, 5, 9, 10, 11, 12, 15, 16],
}

_MS_TABLE_CACHE = {}


def _ms_ode(vm_h, t, apd):
    vm, h = vm_h[0], vm_h[1]
    tau_out = 5.4
    tau_in = 0.3
    tau_open = 80.0
    tau_close = apd / math.log(tau_out / (2.9 * tau_in))
    dhdt = (1.0 - h) / tau_open if vm < 0.1 else -h / tau_close
    j_in = h * (vm * vm) * (1.0 - vm) / tau_in
    j_out = -vm / tau_out
    i_stim = 0.05 if t <= 5.0 else 0.0
    return [(j_in + j_out) + i_stim, dhdt]


def get_ref_ms_table(apd_min=100, apd_max=450, cycle_length=480):
    key = (int(apd_min), int(apd_max), int(cycle_length))
    if key not in _MS_TABLE_CACHE:
        t = np.linspace(0.0, float(cycle_length - 1), int(cycle_length))
        apds = list(range(int(apd_min), int(apd_max) + 1))
        table = np.zeros((len(apds), int(cycle_length)), dtype=np.float64)
        for idx, apd_i in enumerate(apds):
            sol = odeint(_ms_ode, [0.0, 1.0], t, args=(float(apd_i),))
            table[idx, :] = sol[:, 0]
        _MS_TABLE_CACHE[key] = (table, int(apd_min))
    return _MS_TABLE_CACHE[key]


def orthonormalize_frame(fibre, sheet, normal):
    f = np.asarray(fibre, dtype=np.float64).copy()
    s = np.asarray(sheet, dtype=np.float64).copy()
    f_norm = np.linalg.norm(f, axis=1, keepdims=True)
    f = np.where(f_norm > 1e-12, f / np.maximum(f_norm, 1e-12), np.array([[1.0, 0.0, 0.0]]))
    s = s - np.sum(s * f, axis=1, keepdims=True) * f
    s_norm = np.linalg.norm(s, axis=1, keepdims=True)
    fb = np.cross(f, np.array([[0.0, 0.0, 1.0]]))
    fb_n = np.linalg.norm(fb, axis=1, keepdims=True)
    fb = np.where(fb_n > 1e-6, fb / np.maximum(fb_n, 1e-12), np.array([[0.0, 1.0, 0.0]]))
    s = np.where(s_norm > 1e-12, s / np.maximum(s_norm, 1e-12), fb)
    n = np.cross(f, s)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return f, s, n


def resolve_ref_params(params_dict=None):
    p = dict(NOMINAL_EP)
    if params_dict:
        p.update(params_dict)
    if params_dict and "cv_scale" in params_dict:
        cv = float(params_dict["cv_scale"])
        for k in (
            "fibre_speed",
            "sheet_speed",
            "normal_speed",
            "endo_dense_speed",
            "endo_sparse_speed",
            "purkinje_speed",
        ):
            p[k] = NOMINAL_EP[k] * cv
    return p


def ref_forward_simulate(mesh_dict, scar_mask, params_dict=None, mv_gain_scale=1.0, cycle_length=480):
    """Independent exact implementation of CONTRACT.md Section 3."""
    p = resolve_ref_params(params_dict)
    xyz = np.asarray(mesh_dict["xyz"], dtype=np.float64)
    tetra = np.asarray(mesh_dict["tetra"], dtype=np.int32)
    elec_base = np.asarray(mesh_dict["electrodes"], dtype=np.float64)
    lvendo = np.asarray(mesh_dict["lvendo"], dtype=np.int32)
    rvendo = np.asarray(mesh_dict["rvendo"], dtype=np.int32)
    root_nodes = np.asarray(mesh_dict["root_nodes"], dtype=np.int32)
    root_dists = np.asarray(mesh_dict["root_dists"], dtype=np.float64)
    ab_cut = np.asarray(mesh_dict["ab_cut"], dtype=np.float64)
    aprt = np.asarray(mesh_dict["aprt"], dtype=np.float64)
    rvlv = np.asarray(mesh_dict["rvlv"], dtype=np.float64)
    tm = np.asarray(mesh_dict["tm"], dtype=np.float64)
    mask = np.asarray(scar_mask, dtype=np.int32).reshape(-1)
    n_nodes = xyz.shape[0]

    f, s, n = orthonormalize_frame(mesh_dict["fibre"], mesh_dict["sheet"], mesh_dict["normal"])

    # Unique undirected edges
    edge_blocks = [
        np.sort(tetra[:, [a, b]], axis=1)
        for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    ]
    edge = np.unique(np.vstack(edge_blocks), axis=0).astype(np.int32)
    u, v = edge[:, 0], edge[:, 1]
    ev = xyz[u] - xyz[v]
    elen = np.linalg.norm(ev, axis=1)

    is_endo = np.zeros(n_nodes, dtype=bool)
    is_endo[lvendo] = True
    is_endo[rvendo] = True
    both_endo = is_endo[u] & is_endo[v]
    ab_mid = 0.5 * (ab_cut[u] + ab_cut[v])
    is_dense = both_endo & (ab_mid <= LV_DENSE_AB_CUT_THRESHOLD)
    is_sparse = both_endo & (ab_mid > LV_DENSE_AB_CUT_THRESHOLD) & (ab_mid <= ENDO_FAST_MAX_AB_CUT_THRESHOLD)

    vf, vs, vn = float(p["fibre_speed"]), float(p["sheet_speed"]), float(p["normal_speed"])
    cu = np.sqrt(
        (np.sum(ev * f[u], axis=1) / vf) ** 2
        + (np.sum(ev * s[u], axis=1) / vs) ** 2
        + (np.sum(ev * n[u], axis=1) / vn) ** 2
    )
    cv = np.sqrt(
        (np.sum(ev * f[v], axis=1) / vf) ** 2
        + (np.sum(ev * s[v], axis=1) / vs) ** 2
        + (np.sum(ev * n[v], axis=1) / vn) ** 2
    )
    myo_cost = 0.5 * (cu + cv)

    base_cost = np.where(
        is_dense,
        elen / float(p["endo_dense_speed"]),
        np.where(is_sparse, elen / float(p["endo_sparse_speed"]), myo_cost),
    )

    s_scar = float(p["scar_cv_scale"])
    s_bz = float(p["bz_cv_scale"])
    m_node = np.where(mask == 1, s_scar, np.where(mask == 2, s_bz, 1.0))
    edge_cost = base_cost / (0.5 * (m_node[u] + m_node[v]))

    # Multi-source shortest path via super-source
    t_roots = root_dists / float(p["purkinje_speed"])
    t_roots_shift = t_roots - np.min(t_roots)
    rows = np.concatenate([u, v, np.full(root_nodes.size, n_nodes, dtype=np.int32)])
    cols = np.concatenate([v, u, root_nodes])
    vals = np.concatenate([edge_cost, edge_cost, t_roots_shift + 1e-12])
    graph = csr_matrix((vals, (rows, cols)), shape=(n_nodes + 1, n_nodes + 1))
    dist = dijkstra(graph, directed=True, indices=n_nodes)[:n_nodes]
    lat = np.asarray(dist - np.min(dist), dtype=np.float64)

    # Spatial APD & bilinear Vm
    q = (
        float(p["g_ab"]) * ab_cut
        + float(p["g_aprt"]) * aprt
        + float(p["g_rvlv"]) * rvlv
        + float(p["g_tm"]) * tm
    )
    q_norm = (q - np.min(q)) / (np.max(q) - np.min(q) + 1e-8)
    apd0 = float(p["apd_min"]) + q_norm * (float(p["apd_max"]) - float(p["apd_min"]))
    bz_ratio = float(p["apd_bz_ratio"])
    apd = np.where(mask == 2, apd0 * bz_ratio, apd0)

    table, apd_off = get_ref_ms_table(100, 450, int(cycle_length))
    apd_max_tbl = float(apd_off + table.shape[0] - 1)
    apd = np.clip(apd, float(apd_off), apd_max_tbl)

    t_grid = np.arange(int(cycle_length), dtype=np.float64)[None, :]
    tau = t_grid - lat[:, None]
    active = tau >= 0.0
    af = np.clip(apd - float(apd_off), 0.0, float(table.shape[0] - 1) - 1e-9)
    a0 = np.floor(af).astype(np.int32)
    wa = (af - a0)[:, None]

    tau_c = np.clip(tau, 0.0, float(table.shape[1] - 1) - 1e-9)
    t0 = np.floor(tau_c).astype(np.int32)
    wt = tau_c - t0

    v00 = table[a0[:, None], t0]
    v01 = table[a0[:, None], t0 + 1]
    v10 = table[a0[:, None] + 1, t0]
    v11 = table[a0[:, None] + 1, t0 + 1]
    vm = (1.0 - wa) * ((1.0 - wt) * v00 + wt * v01) + wa * ((1.0 - wt) * v10 + wt * v11)
    vm = np.where(active, vm, 0.0)
    vm = np.where(mask[:, None] == 1, vm * float(p["scar_vm_scale"]), vm)

    # Volumetric tetrahedral pseudo-ECG
    elec = elec_base.copy()
    elec_dz_cm = float(p.get("elec_dz_cm", 0.0))
    if elec_dz_cm != 0.0:
        elec[4:10, 2] += elec_dz_cm

    tetra_centre = np.mean(xyz[tetra, :], axis=1)
    d = xyz[tetra[:, 3], :]
    a = xyz[tetra[:, 0], :] - d
    b = xyz[tetra[:, 1], :] - d
    c = xyz[tetra[:, 2], :] - d
    vol = np.abs(np.einsum("ij,ij->i", a, np.cross(b, c)))
    w_vol = vol / np.sum(vol)

    mg = np.stack((a, b, c), axis=-1)
    G = np.moveaxis(np.linalg.inv(mg), 1, 2)  # (M, 3, 3)

    r = tetra_centre[None, :, :] - elec[:, None, :]  # (10, M, 3)
    r_inv3 = np.sum(r ** 2, axis=2) ** (-1.5)
    dr = r * (r_inv3 * w_vol[None, :])[:, :, None]
    coeff = np.einsum("emj,mjk->emk", dr, G)  # (10, M, 3)

    L_bsp = np.zeros((10, n_nodes), dtype=np.float64)
    for k in range(3):
        np.add.at(L_bsp, (slice(None), tetra[:, k]), coeff[:, :, k])
    np.add.at(L_bsp, (slice(None), tetra[:, 3]), -np.sum(coeff, axis=2))

    M_8 = np.zeros((8, 10), dtype=np.float64)
    M_8[0, 0], M_8[0, 1] = 1.0, -1.0
    M_8[1, 2], M_8[1, 1] = 1.0, -1.0
    for i in range(6):
        M_8[2 + i, 4 + i] = 1.0
        M_8[2 + i, 0:3] = -1.0 / 3.0

    ecg = (M_8 @ L_bsp) @ vm
    ecg = ecg - 0.5 * (ecg[:, 0:1] + ecg[:, -1:])
    ecg = ecg * (float(mv_gain_scale) * float(p.get("global_gain", 1.0)))
    return lat, apd, vm, np.asarray(ecg, dtype=np.float64)


def build_ref_bz_halo(xyz, tv, scar_bool, bz_radius_cm=0.85):
    pts = np.asarray(xyz, dtype=np.float64)
    lv = np.asarray(tv, dtype=np.float64) < 0.5
    scar_lv = np.asarray(scar_bool, dtype=bool) & lv
    mask = np.zeros(pts.shape[0], dtype=np.int32)
    scar_idx = np.where(scar_lv)[0]
    if scar_idx.size == 0:
        return mask
    mask[scar_idx] = 1
    if bz_radius_cm > 0.0:
        cand = np.where((mask == 0) & lv)[0]
        if cand.size > 0:
            dists, _ = cKDTree(pts[scar_idx]).query(pts[cand], k=1)
            mask[cand[dists <= float(bz_radius_cm)]] = 2
    return mask


def _rotation_matrix_xyz(rx_deg, ry_deg, rz_deg):
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def deform_patient_mesh(base_mesh, scale_xyz=(1.0, 1.0, 1.0), rot_deg=(0.0, 0.0, 0.0), wt_scale=1.0):
    """Apply diffeomorphic LV wall-thickness scaling, anisotropic scaling, and 3D rotation."""
    mesh = {k: np.array(v, copy=True) for k, v in base_mesh.items()}
    xyz = mesh["xyz"].astype(np.float64).copy()
    tv = mesh["tv"]
    tet = mesh["tetra"]

    # 1. Wall-thickness scaling along LV transmural columns (4 nodes per column: tm = 1, 2/3, 1/3, 0)
    lv_count = int(np.sum(tv < 0.5))
    assert lv_count % 4 == 0, "Unexpected LV node count"
    xyz_orig = xyz.copy()
    if abs(wt_scale - 1.0) > 1e-9:
        cols = xyz_orig[:lv_count].reshape(-1, 4, 3)
        endo = cols[:, 0:1, :]
        cols_new = endo + float(wt_scale) * (cols - endo)
        xyz[:lv_count] = cols_new.reshape(lv_count, 3)

        # Smoothly shift RV nodes by nearest LV epicardial displacement to preserve mixed-tet quality
        epi_idx = np.arange(3, lv_count, 4)
        epi_disp = xyz[epi_idx] - xyz_orig[epi_idx]
        rv_idx = np.where(tv >= 0.5)[0]
        if rv_idx.size > 0:
            tree = cKDTree(xyz_orig[epi_idx])
            dists, nn = tree.query(xyz_orig[rv_idx], k=4)
            w = 1.0 / (dists + 0.15) ** 2
            w = w / np.sum(w, axis=1, keepdims=True)
            rv_disp = np.sum(epi_disp[nn] * w[:, :, None], axis=1)
            xyz[rv_idx] = xyz_orig[rv_idx] + rv_disp

    # 2. Anisotropic ventricular scaling
    sc = np.asarray(scale_xyz, dtype=np.float64)
    xyz = xyz * sc[None, :]

    # 3. 3D cardiac orientation rotation (centered)
    R = _rotation_matrix_xyz(*rot_deg)
    xyz = xyz @ R.T
    xyz = xyz - np.mean(xyz, axis=0, keepdims=True)

    # Rotate and re-orthonormalize myocardial fiber frames
    f = (mesh["fibre"] * sc[None, :]) @ R.T
    s = (mesh["sheet"] * sc[None, :]) @ R.T
    n = (mesh["normal"] * sc[None, :]) @ R.T
    f, s, n = orthonormalize_frame(f, s, n)

    # Verify strict diffeomorphism (all tetrahedra remain positively oriented)
    a = xyz[tet[:, 0]] - xyz[tet[:, 3]]
    b = xyz[tet[:, 1]] - xyz[tet[:, 3]]
    c = xyz[tet[:, 2]] - xyz[tet[:, 3]]
    svol = np.einsum("ij,ij->i", a, np.cross(b, c))
    assert float(np.min(svol)) > 1e-4, f"Inverted/degenerate tetrahedron: min svol={np.min(svol)}"

    mesh["xyz"] = xyz
    mesh["fibre"] = f
    mesh["sheet"] = s
    mesh["normal"] = n
    mesh["root_dists"] = mesh["root_dists"] * float((sc[0] * sc[1] * sc[2]) ** (1.0 / 3.0))

    # Canonical per-mesh mV calibration factor so healthy nominal ECG peaks near 1.05 mV
    _, _, _, raw_ecg = ref_forward_simulate(
        mesh, np.zeros(xyz.shape[0], dtype=np.int32), params_dict=None, mv_gain_scale=1.0, cycle_length=480
    )
    mv_gain_scale = float(1.05 / (np.max(np.abs(raw_ecg)) + 1e-12))
    return mesh, mv_gain_scale


def synthesize_scar_core(
    mesh_dict,
    target_aha_zones,
    transmural_type="transmural",
    radius_cm=2.2,
    base_threshold=0.50,
    transmural_decay=0.15,
    noise_amp=0.35,
    seed=0,
):
    rng = np.random.default_rng(int(seed))
    pts = mesh_dict["xyz"]
    tm = mesh_dict["tm"]
    tv = mesh_dict["tv"]
    aha = mesh_dict["aha"]
    lv = tv < 0.5

    mins = pts.min(axis=0) - 0.5
    maxs = pts.max(axis=0) + 0.5
    grid_n = 20
    smooth_grid = nd.gaussian_filter(rng.random((grid_n, grid_n, grid_n)), sigma=3.5)
    coords = ((pts - mins) / (maxs - mins + 1e-12) * (grid_n - 1.0)).T
    noise = nd.map_coordinates(smooth_grid, coords, order=1)
    noise = (noise - np.mean(noise)) / (np.std(noise) + 1e-8)

    roi = np.isin(aha, target_aha_zones) & lv
    center_xyz = np.mean(pts[roi], axis=0)
    dist = np.linalg.norm(pts - center_xyz[None, :], axis=1)
    field = np.exp(-0.5 * (dist / float(radius_cm)) ** 2) + float(noise_amp) * 0.18 * noise
    thresh = float(base_threshold) + float(transmural_decay) * (1.0 - tm)
    if transmural_type == "subendo":
        return lv & (field > thresh) & (tm > 0.45)
    return lv & (field > thresh)


def apply_ecg_confounders(
    ecg_clean,
    dt_shift_ms=0.0,
    jitter_max=0.04,
    wander_amp=0.05,
    snr_db=20.0,
    corrupt_lead=None,
    seed=0,
):
    rng = np.random.default_rng(int(seed))
    n_leads, t_len = ecg_clean.shape
    t_idx = np.arange(t_len, dtype=np.float64)

    # 1. Exact CONTRACT 4.2 QRS-onset timing shift
    ecg = np.zeros_like(ecg_clean, dtype=np.float64)
    for l in range(n_leads):
        ecg[l] = np.interp(t_idx - float(dt_shift_ms), t_idx, ecg_clean[l], left=0.0, right=0.0)

    # 2. Per-lead calibration jitter
    if jitter_max > 0.0:
        gains = 1.0 + rng.uniform(-float(jitter_max), float(jitter_max), size=(n_leads, 1))
        ecg = ecg * gains

    # 3. Slow respiratory baseline wander (0.35-0.85 Hz)
    if wander_amp > 0.0:
        t_sec = t_idx / 1000.0
        freqs = rng.uniform(0.35, 0.85, size=(n_leads, 1))
        phases = rng.uniform(0.0, 2.0 * math.pi, size=(n_leads, 1))
        amps = rng.uniform(0.4 * float(wander_amp), float(wander_amp), size=(n_leads, 1))
        ecg = ecg + amps * np.sin(2.0 * math.pi * freqs * t_sec[None, :] + phases)

    # 4. Additive Gaussian sensor noise (SNR relative to clean ECG power)
    sig_pow = float(np.mean(ecg_clean ** 2))
    noise_std = math.sqrt(sig_pow / (10.0 ** (float(snr_db) / 10.0)))
    ecg = ecg + rng.normal(0.0, noise_std, size=ecg.shape)

    # 5. Optional single-lead severe high-frequency burst/saturation corruption clipped to [-1.5, 1.5] mV
    if corrupt_lead is not None:
        cl = int(corrupt_lead)
        t_sec = t_idx / 1000.0
        burst = (
            1.35 * np.sin(2.0 * math.pi * 43.0 * t_sec + 0.7)
            + 0.95 * np.cos(2.0 * math.pi * 71.0 * t_sec + 1.4)
            + rng.normal(0.0, 0.85, size=t_len)
        )
        # Add realistic saturation plateaus
        burst[60:190] += 1.4
        burst[260:370] -= 1.5
        ecg[cl] = np.clip(ecg[cl] + burst, -1.5, 1.5)

    return np.asarray(ecg, dtype=np.float64)


def _save_case_inputs(case_dir, case_id, mesh_dict, ecg_obs, mv_gain_scale, bz_radius_cm=0.85):
    os.makedirs(case_dir, exist_ok=True)
    np.savez(os.path.join(case_dir, "mesh.npz"), **mesh_dict)
    np.save(os.path.join(case_dir, "ecg_observed.npy"), np.asarray(ecg_obs, dtype=np.float64))
    meta = {
        "case_id": case_id,
        "fs_hz": 1000,
        "n_samples": 480,
        "bz_radius_cm": float(bz_radius_cm),
        "scar_cv_scale": 0.10,
        "bz_cv_scale": 0.50,
        "scar_vm_scale": 0.15,
        "mv_gain_scale": float(mv_gain_scale),
        "nominal_ep": dict(NOMINAL_EP),
    }
    with open(os.path.join(case_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    return meta


def build_hidden_part_a_suite(base_mesh, out_root):
    """Build 5 independent hidden Part A forward physics verification cases."""
    specs = [
        {
            "case_id": "pa_01_healthy_rot_ep",
            "scale": (1.07, 0.96, 1.04),
            "rot": (6.0, -5.0, 7.0),
            "wt": 1.16,
            "scar_kind": "healthy",
            "ep": {
                "cv_scale": 0.84, "apd_max": 368.0, "apd_min": 176.0, "g_tm": -0.10,
                "apd_bz_ratio": 1.30, "dt_shift_ms": 0.0, "elec_dz_cm": 0.0, "global_gain": 1.08,
            },
        },
        {
            "case_id": "pa_02_transmural_chronic_clip_hi",
            "scale": (0.97, 1.09, 1.02),
            "rot": (-7.0, 4.0, -5.0),
            "wt": 0.90,
            "scar_kind": ("B3", "transmural", 2.2, 501),
            "ep": {
                "cv_scale": 0.91, "apd_max": 378.0, "apd_min": 185.0, "g_tm": 0.45,
                "apd_bz_ratio": 1.38, "dt_shift_ms": 0.0, "elec_dz_cm": 0.75, "global_gain": 0.94,
            },
        },
        {
            "case_id": "pa_03_subendo_acute_clip_lo",
            "scale": (1.05, 1.02, 0.96),
            "rot": (4.0, 8.0, -6.0),
            "wt": 1.10,
            "scar_kind": ("A1", "subendo", 2.4, 502),
            "ep": {
                "cv_scale": 1.18, "apd_max": 302.0, "apd_min": 172.0, "g_tm": 0.52,
                "apd_bz_ratio": 0.56, "dt_shift_ms": 0.0, "elec_dz_cm": -1.25, "global_gain": 1.05,
            },
        },
        {
            "case_id": "pa_04_bifocal_large_dz",
            "scale": (1.10, 1.04, 1.08),
            "rot": (-6.0, -7.0, 5.0),
            "wt": 0.85,
            "scar_kind": ("bifocal", "A4", "B2", 1.85, 503),
            "ep": {
                "cv_scale": 1.04, "apd_max": 340.0, "apd_min": 195.0, "g_tm": 0.20,
                "apd_bz_ratio": 1.25, "dt_shift_ms": 0.0, "elec_dz_cm": -1.90, "global_gain": 0.91,
            },
        },
        {
            "case_id": "pa_05_apical_acute_extreme_ep",
            "scale": (0.96, 0.97, 1.13),
            "rot": (8.0, -6.0, 8.0),
            "wt": 1.22,
            "scar_kind": ("A2", "transmural", 2.1, 504),
            "ep": {
                "cv_scale": 0.79, "apd_max": 372.0, "apd_min": 218.0, "g_tm": -0.14,
                "apd_bz_ratio": 0.61, "dt_shift_ms": 0.0, "elec_dz_cm": 1.85, "global_gain": 1.09,
            },
        },
    ]

    cases = []
    for sp in specs:
        mesh, mv_gain = deform_patient_mesh(base_mesh, sp["scale"], sp["rot"], sp["wt"])
        sk = sp["scar_kind"]
        if sk == "healthy":
            mask = np.zeros(mesh["xyz"].shape[0], dtype=np.int32)
        elif sk[0] == "bifocal":
            c1 = synthesize_scar_core(mesh, AHA_TERRITORIES[sk[1]], "transmural", sk[3], seed=sk[4])
            c2 = synthesize_scar_core(mesh, AHA_TERRITORIES[sk[2]], "transmural", sk[3], seed=sk[4] + 100)
            mask = build_ref_bz_halo(mesh["xyz"], mesh["tv"], c1 | c2, 0.85)
        else:
            core = synthesize_scar_core(mesh, AHA_TERRITORIES[sk[0]], sk[1], sk[2], seed=sk[3])
            mask = build_ref_bz_halo(mesh["xyz"], mesh["tv"], core, 0.85)

        lat, apd, vm, ecg = ref_forward_simulate(mesh, mask, sp["ep"], mv_gain, 480)
        cdir = os.path.join(out_root, sp["case_id"])
        _save_case_inputs(cdir, sp["case_id"], mesh, ecg, mv_gain)
        mask_path = os.path.join(cdir, "input_scar_mask.npy")
        params_path = os.path.join(cdir, "input_params.json")
        np.save(mask_path, mask)
        with open(params_path, "w", encoding="utf-8") as f:
            json.dump(sp["ep"], f, indent=2)
        cases.append({
            "case_id": sp["case_id"],
            "case_dir": cdir,
            "mask_path": mask_path,
            "params_path": params_path,
            "mesh": mesh,
            "mask": mask,
            "ep": sp["ep"],
            "mv_gain_scale": mv_gain,
            "ref_lat": lat,
            "ref_apd": apd,
            "ref_ecg": ecg,
        })
    return cases


def build_hidden_part_b_cohort(base_mesh, out_root):
    """Build 16-case hidden adversarial clinical cohort across 6 distinct regimes (3 Healthy + 13 MI)."""
    specs = [
        # --- Regime 1: healthy_controls (3 cases) ---
        {
            "case_id": "b01_healthy_hypertrophic_ep",
            "family": "healthy_controls",
            "is_mi": False,
            "scale": (1.08, 0.97, 1.05),
            "rot": (6.0, -5.0, 7.0),
            "wt": 1.18,
            "scar": None,
            "ep": {"cv_scale": 0.83, "apd_max": 368.0, "apd_min": 178.0, "g_tm": -0.08,
                   "apd_bz_ratio": 1.30, "dt_shift_ms": 7.5, "elec_dz_cm": 1.20, "global_gain": 1.07},
            "conf": {"jitter": 0.04, "wander": 0.06, "snr": 20.0, "corrupt_lead": None, "seed": 1101},
        },
        {
            "case_id": "b02_healthy_dilated_timing_elec",
            "family": "healthy_controls",
            "is_mi": False,
            "scale": (0.96, 1.11, 0.98),
            "rot": (-8.0, 6.0, -4.0),
            "wt": 0.85,
            "scar": None,
            "ep": {"cv_scale": 1.17, "apd_max": 304.0, "apd_min": 212.0, "g_tm": 0.52,
                   "apd_bz_ratio": 1.30, "dt_shift_ms": -10.0, "elec_dz_cm": -1.70, "global_gain": 0.93},
            "conf": {"jitter": 0.05, "wander": 0.09, "snr": 17.0, "corrupt_lead": None, "seed": 1102},
        },
        {
            "case_id": "b03_healthy_v2_burst",
            "family": "healthy_controls",
            "is_mi": False,
            "scale": (1.04, 1.04, 1.12),
            "rot": (5.0, 8.0, -6.0),
            "wt": 1.08,
            "scar": None,
            "ep": {"cv_scale": 0.91, "apd_max": 352.0, "apd_min": 195.0, "g_tm": 0.35,
                   "apd_bz_ratio": 1.30, "dt_shift_ms": 5.0, "elec_dz_cm": 0.80, "global_gain": 1.04},
            "conf": {"jitter": 0.04, "wander": 0.07, "snr": 18.0, "corrupt_lead": 3, "seed": 1103},
        },
        # --- Regime 2: transmural_chronic_mi (3 cases) ---
        {
            "case_id": "b04_anterior_transmural_chronic",
            "family": "transmural_chronic_mi",
            "is_mi": True,
            "scale": (1.06, 0.98, 1.03),
            "rot": (5.0, -4.0, 6.0),
            "wt": 1.12,
            "scar": ("single", AHA_TERRITORIES["A4"], "transmural", 2.20, 2104),
            "ep": {"cv_scale": 0.88, "apd_max": 348.0, "apd_min": 185.0, "g_tm": 0.18,
                   "apd_bz_ratio": 1.32, "dt_shift_ms": 6.0, "elec_dz_cm": 0.90, "global_gain": 1.05},
            "conf": {"jitter": 0.03, "wander": 0.05, "snr": 20.0, "corrupt_lead": None, "seed": 1104},
        },
        {
            "case_id": "b05_inferior_transmural_chronic",
            "family": "transmural_chronic_mi",
            "is_mi": True,
            "scale": (0.97, 1.09, 1.02),
            "rot": (-7.0, 5.0, -5.0),
            "wt": 0.90,
            "scar": ("single", AHA_TERRITORIES["B2"], "transmural", 2.25, 2105),
            "ep": {"cv_scale": 1.12, "apd_max": 312.0, "apd_min": 204.0, "g_tm": 0.42,
                   "apd_bz_ratio": 1.28, "dt_shift_ms": -8.0, "elec_dz_cm": -1.10, "global_gain": 0.95},
            "conf": {"jitter": 0.04, "wander": 0.07, "snr": 18.0, "corrupt_lead": None, "seed": 1105},
        },
        {
            "case_id": "b06_lateral_transmural_chronic",
            "family": "transmural_chronic_mi",
            "is_mi": True,
            "scale": (1.11, 1.05, 0.96),
            "rot": (4.0, 7.0, -8.0),
            "wt": 1.20,
            "scar": ("single", AHA_TERRITORIES["B1"], "transmural", 2.15, 2106),
            "ep": {"cv_scale": 0.82, "apd_max": 362.0, "apd_min": 178.0, "g_tm": -0.05,
                   "apd_bz_ratio": 1.36, "dt_shift_ms": 9.0, "elec_dz_cm": 1.40, "global_gain": 1.06},
            "conf": {"jitter": 0.04, "wander": 0.06, "snr": 18.0, "corrupt_lead": None, "seed": 1106},
        },
        # --- Regime 3: subendocardial_mi (3 cases) ---
        {
            "case_id": "b07_septal_subendo_chronic",
            "family": "subendocardial_mi",
            "is_mi": True,
            "scale": (1.02, 1.07, 1.08),
            "rot": (-5.0, -6.0, 4.0),
            "wt": 1.15,
            "scar": ("single", AHA_TERRITORIES["A1"], "subendo", 2.40, 2107),
            "ep": {"cv_scale": 0.94, "apd_max": 338.0, "apd_min": 192.0, "g_tm": 0.38,
                   "apd_bz_ratio": 1.26, "dt_shift_ms": -5.5, "elec_dz_cm": -0.80, "global_gain": 0.98},
            "conf": {"jitter": 0.03, "wander": 0.05, "snr": 19.0, "corrupt_lead": None, "seed": 1107},
        },
        {
            "case_id": "b08_inferolateral_subendo_chronic",
            "family": "subendocardial_mi",
            "is_mi": True,
            "scale": (0.96, 0.98, 1.10),
            "rot": (7.0, -3.0, -6.0),
            "wt": 0.86,
            "scar": ("single", AHA_TERRITORIES["B3"], "subendo", 2.50, 2108),
            "ep": {"cv_scale": 1.09, "apd_max": 318.0, "apd_min": 182.0, "g_tm": 0.10,
                   "apd_bz_ratio": 1.34, "dt_shift_ms": 7.0, "elec_dz_cm": 1.30, "global_gain": 1.03},
            "conf": {"jitter": 0.04, "wander": 0.07, "snr": 18.0, "corrupt_lead": None, "seed": 1108},
        },
        {
            "case_id": "b09_apical_subendo_acute",
            "family": "subendocardial_mi",
            "is_mi": True,
            "scale": (1.05, 1.01, 0.97),
            "rot": (-6.0, 8.0, 5.0),
            "wt": 1.04,
            "scar": ("single", AHA_TERRITORIES["A2"], "subendo", 2.35, 2109),
            "ep": {"cv_scale": 0.86, "apd_max": 355.0, "apd_min": 205.0, "g_tm": 0.48,
                   "apd_bz_ratio": 0.64, "dt_shift_ms": -6.5, "elec_dz_cm": -1.20, "global_gain": 0.94},
            "conf": {"jitter": 0.04, "wander": 0.06, "snr": 19.0, "corrupt_lead": None, "seed": 1109},
        },
        # --- Regime 4: acute_ischemic_mi (3 cases) ---
        {
            "case_id": "b10_anterior_transmural_acute",
            "family": "acute_ischemic_mi",
            "is_mi": True,
            "scale": (1.09, 0.96, 1.04),
            "rot": (8.0, -5.0, -3.0),
            "wt": 0.88,
            "scar": ("single", AHA_TERRITORIES["A3"], "transmural", 2.25, 2110),
            "ep": {"cv_scale": 1.15, "apd_max": 308.0, "apd_min": 198.0, "g_tm": 0.30,
                   "apd_bz_ratio": 0.60, "dt_shift_ms": 8.5, "elec_dz_cm": -1.50, "global_gain": 1.07},
            "conf": {"jitter": 0.04, "wander": 0.06, "snr": 18.0, "corrupt_lead": None, "seed": 1110},
        },
        {
            "case_id": "b11_lateral_transmural_acute",
            "family": "acute_ischemic_mi",
            "is_mi": True,
            "scale": (0.98, 1.12, 1.01),
            "rot": (-4.0, 7.0, 8.0),
            "wt": 1.18,
            "scar": ("single", AHA_TERRITORIES["B1"], "transmural", 2.20, 2111),
            "ep": {"cv_scale": 0.85, "apd_max": 366.0, "apd_min": 180.0, "g_tm": -0.10,
                   "apd_bz_ratio": 0.66, "dt_shift_ms": -9.5, "elec_dz_cm": 1.60, "global_gain": 0.92},
            "conf": {"jitter": 0.05, "wander": 0.08, "snr": 17.0, "corrupt_lead": None, "seed": 1111},
        },
        {
            "case_id": "b12_inferior_transmural_acute",
            "family": "acute_ischemic_mi",
            "is_mi": True,
            "scale": (1.03, 1.06, 1.11),
            "rot": (6.0, 4.0, -7.0),
            "wt": 0.95,
            "scar": ("single", AHA_TERRITORIES["B2"], "transmural", 2.15, 2112),
            "ep": {"cv_scale": 1.05, "apd_max": 342.0, "apd_min": 208.0, "g_tm": 0.50,
                   "apd_bz_ratio": 0.58, "dt_shift_ms": 4.5, "elec_dz_cm": -0.90, "global_gain": 1.02},
            "conf": {"jitter": 0.03, "wander": 0.05, "snr": 19.0, "corrupt_lead": None, "seed": 1112},
        },
        # --- Regime 5: bifocal_multifoci_mi (2 cases) ---
        {
            "case_id": "b13_bifocal_ant_inf_chronic",
            "family": "bifocal_multifoci_mi",
            "is_mi": True,
            "scale": (1.04, 1.02, 1.06),
            "rot": (-5.0, 4.0, 6.0),
            "wt": 1.05,
            "scar": ("bifocal", [1, 7, 13], [4, 10, 15], "transmural", 1.80, 2113),
            "ep": {"cv_scale": 0.92, "apd_max": 335.0, "apd_min": 188.0, "g_tm": 0.22,
                   "apd_bz_ratio": 1.30, "dt_shift_ms": 5.5, "elec_dz_cm": 0.70, "global_gain": 1.04},
            "conf": {"jitter": 0.03, "wander": 0.05, "snr": 19.0, "corrupt_lead": None, "seed": 1113},
        },
        {
            "case_id": "b14_bifocal_sep_lat_acute",
            "family": "bifocal_multifoci_mi",
            "is_mi": True,
            "scale": (0.97, 1.08, 0.99),
            "rot": (6.0, -7.0, -4.0),
            "wt": 0.92,
            "scar": ("bifocal", [2, 8, 14], [5, 11, 16], "transmural", 1.75, 2114),
            "ep": {"cv_scale": 1.10, "apd_max": 322.0, "apd_min": 196.0, "g_tm": 0.35,
                   "apd_bz_ratio": 0.62, "dt_shift_ms": -7.0, "elec_dz_cm": -1.00, "global_gain": 0.96},
            "conf": {"jitter": 0.04, "wander": 0.06, "snr": 19.0, "corrupt_lead": None, "seed": 1114},
        },
        # --- Regime 6: severe_confounder_and_lead_corruption (2 cases) ---
        {
            "case_id": "b15_anterior_v3_burst_chronic",
            "family": "severe_confounder_and_lead_corruption",
            "is_mi": True,
            "scale": (1.12, 0.97, 1.08),
            "rot": (-8.0, 7.0, -6.0),
            "wt": 1.22,
            "scar": ("single", AHA_TERRITORIES["A4"], "transmural", 2.20, 2115),
            "ep": {"cv_scale": 0.84, "apd_max": 358.0, "apd_min": 175.0, "g_tm": 0.05,
                   "apd_bz_ratio": 1.33, "dt_shift_ms": 11.0, "elec_dz_cm": -1.85, "global_gain": 1.08},
            "conf": {"jitter": 0.055, "wander": 0.09, "snr": 16.0, "corrupt_lead": 4, "seed": 1115},
        },
        {
            "case_id": "b16_inferolateral_ii_burst_acute",
            "family": "severe_confounder_and_lead_corruption",
            "is_mi": True,
            "scale": (0.96, 1.13, 0.97),
            "rot": (9.0, -6.0, 7.0),
            "wt": 0.83,
            "scar": ("single", AHA_TERRITORIES["B3"], "transmural", 2.30, 2116),
            "ep": {"cv_scale": 1.18, "apd_max": 302.0, "apd_min": 214.0, "g_tm": 0.55,
                   "apd_bz_ratio": 0.63, "dt_shift_ms": -11.0, "elec_dz_cm": 1.85, "global_gain": 0.92},
            "conf": {"jitter": 0.055, "wander": 0.09, "snr": 16.0, "corrupt_lead": 1, "seed": 1116},
        },
    ]

    cohort = []
    manifest_entries = []
    for sp in specs:
        mesh, mv_gain = deform_patient_mesh(base_mesh, sp["scale"], sp["rot"], sp["wt"])
        sc = sp["scar"]
        if sc is None:
            gt_mask = np.zeros(mesh["xyz"].shape[0], dtype=np.int32)
        elif sc[0] == "single":
            core = synthesize_scar_core(mesh, sc[1], sc[2], sc[3], seed=sc[4])
            gt_mask = build_ref_bz_halo(mesh["xyz"], mesh["tv"], core, 0.85)
        elif sc[0] == "bifocal":
            c1 = synthesize_scar_core(mesh, sc[1], sc[3], sc[4], seed=sc[5])
            c2 = synthesize_scar_core(mesh, sc[2], sc[3], sc[4], seed=sc[5] + 100)
            gt_mask = build_ref_bz_halo(mesh["xyz"], mesh["tv"], c1 | c2, 0.85)
        else:
            raise ValueError(sc)

        ep_clean = dict(sp["ep"])
        ep_clean["dt_shift_ms"] = 0.0
        _, _, _, ecg_clean = ref_forward_simulate(mesh, gt_mask, ep_clean, mv_gain, 480)
        cf = sp["conf"]
        ecg_obs = apply_ecg_confounders(
            ecg_clean,
            dt_shift_ms=sp["ep"]["dt_shift_ms"],
            jitter_max=cf["jitter"],
            wander_amp=cf["wander"],
            snr_db=cf["snr"],
            corrupt_lead=cf["corrupt_lead"],
            seed=cf["seed"],
        )

        cdir = os.path.join(out_root, sp["case_id"])
        meta = _save_case_inputs(cdir, sp["case_id"], mesh, ecg_obs, mv_gain)
        manifest_entries.append({"case_id": sp["case_id"], "case_dir": cdir})
        cohort.append({
            "case_id": sp["case_id"],
            "family": sp["family"],
            "is_mi": bool(sp["is_mi"]),
            "case_dir": cdir,
            "mesh": mesh,
            "meta": meta,
            "gt_mask": gt_mask,
            "gt_ep": dict(sp["ep"]),
            "gt_ecg_clean": ecg_clean,
            "corrupt_lead": cf["corrupt_lead"],
        })

    manifest_path = os.path.join(out_root, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"cases": manifest_entries}, f, indent=2)
    return cohort, manifest_path

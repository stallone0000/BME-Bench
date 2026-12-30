"""Independent binary64 reference physics & evaluation engine for hidden verification."""
from pathlib import Path
import numpy as np


HU_TO_RSP_REF = np.array([
    [-2.80, 0.0026],
    [794.05, 0.7933],
    [800.42, 0.80000],
    [899.03, 0.94855],
    [1024.72, 1.02548],
    [1075.93, 1.07548],
    [1136.03, 1.08798],
    [1150.42, 1.09519],
    [1254.20, 1.1432],
    [1428.17, 1.2313],
    [1823.79, 1.4210],
    [2410.21, 1.7041],
], dtype=np.float64)


def load_beam_table(workspace="/workspace"):
    table = np.loadtxt(Path(workspace) / "Simulations" / "beam.dat", dtype=np.float64)
    return table[:, 0].copy(), table[:, 1].copy()


def validate_case_contract(case):
    """Assert that a generated hidden case strictly satisfies every CONTRACT.md invariant."""
    hu = np.asarray(case["hu"])
    vox = np.asarray(case["vox"])
    lab = np.asarray(case["lab"])
    couch = np.asarray(case["couch"])
    gates = np.asarray(case["gates"])
    delay = np.asarray(case["delay"])
    ranges = np.asarray(case["ranges"])
    dwell = np.asarray(case["dwell"])
    clock = np.asarray(case["clock"])
    traces = np.asarray(case["traces"])

    assert hu.shape == (41, 31, 100), f"bad hu shape {hu.shape}"
    V = vox.shape[0]
    assert vox.shape == (V, 3) and 3 <= V <= 500
    assert lab.shape == (V,) and set(np.unique(lab).tolist()) == {0, 1, 2}
    N, G = gates.shape
    R = ranges.shape[1]
    S, N2, L = traces.shape
    assert 1 <= N <= 100 and N2 == N
    assert 1 <= G <= 6 and 1 <= R <= 8 and 1 <= S <= 6
    assert 2 <= L <= 256
    assert N * G * R <= 2500
    assert couch.shape == (N, 2)
    assert delay.shape == (N, R) and ranges.shape == (N, R)
    assert dwell.shape == (N,) and np.all(dwell >= 0.0)
    assert clock.shape == (L,) and clock[0] == 0.0 and np.all(np.diff(clock) > 0.0)

    # Check CT grid alignment and interface clearance
    vx, vy, vz = vox[:, 0], vox[:, 1], vox[:, 2]
    assert np.all((vx >= -40) & (vx <= 40) & ((vx + 40) % 2 == 0))
    assert np.all((vy >= -30) & (vy <= 30) & ((vy + 30) % 2 == 0))
    assert np.all((vz >= 1) & (vz <= 98))
    assert np.all((vz <= 33) | (vz >= 36)), "scoring sites must be away from z=34/35 interface"

    # Check closed clock domain for every candidate start and end time
    t_start = gates[:, :, None] + delay[:, None, :]
    t_end = t_start + dwell[:, None, None]
    assert np.all(t_start >= clock[0] - 1e-12) and np.all(t_end <= clock[-1] + 1e-12)
    for k, arr in case.items():
        assert np.all(np.isfinite(arr)), f"non-finite in {k}"


def ref_points(case):
    couch = np.asarray(case["couch"], dtype=np.float64)
    gates = np.asarray(case["gates"], dtype=np.float64)
    delay = np.asarray(case["delay"], dtype=np.float64)
    ranges = np.asarray(case["ranges"], dtype=np.float64)
    N, G = gates.shape
    R = ranges.shape[1]
    coords = np.empty((N * G * R, 5), dtype=np.float64)
    idx = 0
    for i in range(N):
        x, y = float(couch[i, 0]), float(couch[i, 1])
        for g in range(G):
            tg = float(gates[i, g])
            for r in range(R):
                coords[idx, 0] = x
                coords[idx, 1] = y
                coords[idx, 2] = float(ranges[i, r])
                coords[idx, 3] = tg + float(delay[i, r])
                coords[idx, 4] = float(i)
                idx += 1
    return coords


def ref_beams(case, coords=None, id_wed=None, sigma=None, hu_to_rsp=None, workspace="/workspace"):
    """Exact binary64 reference implementation of CONTRACT.md unit columns."""
    if coords is None:
        coords = ref_points(case)
    if id_wed is None or sigma is None:
        id_wed, sigma = load_beam_table(workspace)
    if hu_to_rsp is None:
        hu_to_rsp = HU_TO_RSP_REF
    knots = np.arange(len(id_wed), dtype=np.float64)

    hu = np.asarray(case["hu"], dtype=np.float64)
    vox = np.asarray(case["vox"], dtype=np.float64)
    dwell = np.asarray(case["dwell"], dtype=np.float64)
    clock = np.asarray(case["clock"], dtype=np.float64)
    traces = np.asarray(case["traces"], dtype=np.float64)

    S, N, L = traces.shape
    K = coords.shape[0]
    V = vox.shape[0]

    rsp = np.interp(hu + 1000.0, hu_to_rsp[:, 0], hu_to_rsp[:, 1])
    rsp_fixed_cum = np.cumsum(rsp[:, :, :35], axis=2)
    fixed_total = rsp_fixed_cum[:, :, 34]
    rsp_mob_cum = np.cumsum(rsp[:, :, 35:], axis=2)

    vx = vox[:, 0]
    vy = vox[:, 1]
    vz = vox[:, 2].astype(np.int64)
    ix = np.rint((vx + 40.0) / 2.0).astype(np.int64)
    iy = np.rint((vy + 30.0) / 2.0).astype(np.int64)
    is_mob = vz >= 35
    is_fix = ~is_mob

    static_wed_fix = np.zeros(V, dtype=np.float64)
    static_wed_mob = np.zeros(V, dtype=np.float64)
    vol_static = np.zeros(V, dtype=np.float64)
    for v in range(V):
        if is_fix[v]:
            static_wed_fix[v] = rsp_fixed_cum[ix[v], iy[v], vz[v]]
            if vz[v] <= 33:
                vol_static[v] = 0.5 * (rsp[ix[v], iy[v], vz[v]] + rsp[ix[v], iy[v], vz[v] + 1])
        else:
            static_wed_mob[v] = rsp_mob_cum[ix[v], iy[v], vz[v] - 35]
            vol_static[v] = 0.5 * (rsp[ix[v], iy[v], vz[v]] + rsp[ix[v], iy[v], vz[v] + 1])

    sec = np.rint(coords[:, 4]).astype(np.int64)
    t0 = coords[:, 3]
    dw = dwell[sec]
    t_samp = np.stack([t0, t0 + 0.5 * dw, t0 + dw], axis=-1)

    dx_all = np.empty((S, K, 3), dtype=np.float64)
    for s in range(S):
        for i in range(N):
            mask = (sec == i)
            if np.any(mask):
                dx_all[s, mask, :] = np.interp(t_samp[mask, :], clock, traces[s, i, :])

    beams = np.zeros((S, K, V), dtype=np.float64)
    simpson_w = np.array([1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0], dtype=np.float64)
    x0_all = coords[:, 0]
    y0_all = coords[:, 1]
    z0_all = 194.0 - coords[:, 2]

    fix_idx = np.where(is_fix)[0]
    mob_idx = np.where(is_mob)[0]

    if len(fix_idx) > 0:
        z_eval = static_wed_fix[fix_idx][None, :] + z0_all[:, None]
        id_i = np.interp(z_eval, knots, id_wed)
        sig_i = np.interp(z_eval, knots, sigma)
        dx2 = (x0_all[:, None] - vx[fix_idx][None, :]) ** 2
        dy2 = (y0_all[:, None] - vy[fix_idx][None, :]) ** 2
        base_fix = 2000.0 * id_i / (2.0 * np.pi * sig_i ** 2) * np.exp(-(dx2 + dy2) / (2.0 * sig_i ** 2))
        beams[:, :, fix_idx] = (base_fix * vol_static[fix_idx][None, :])[None, :, :]

    if len(mob_idx) > 0:
        mob_iy = iy[mob_idx]
        mob_vx = vx[mob_idx]
        mob_vy = vy[mob_idx]
        mob_wed = static_wed_mob[mob_idx]
        mob_vol = vol_static[mob_idx]
        dy2_mob = (y0_all[:, None] - mob_vy[None, :]) ** 2
        for s in range(S):
            acc = np.zeros((K, len(mob_idx)), dtype=np.float64)
            for q in range(3):
                X_q = dx_all[s, :, q][:, None] + mob_vx[None, :]
                u = np.clip((X_q + 40.0) / 2.0, 0.0, 40.0)
                i0 = np.floor(u).astype(np.int64)
                i1 = np.minimum(i0 + 1, 40)
                fr = u - i0
                w_fix_q = (1.0 - fr) * fixed_total[i0, mob_iy[None, :]] + fr * fixed_total[i1, mob_iy[None, :]]
                z_eval = w_fix_q + mob_wed[None, :] + z0_all[:, None]
                id_i = np.interp(z_eval, knots, id_wed)
                sig_i = np.interp(z_eval, knots, sigma)
                dx2 = (x0_all[:, None] - X_q) ** 2
                dose_q = 2000.0 * id_i / (2.0 * np.pi * sig_i ** 2) * np.exp(-(dx2 + dy2_mob) / (2.0 * sig_i ** 2))
                acc += simpson_w[q] * dose_q
            beams[s][:, mob_idx] = acc * mob_vol[None, :]

    return beams


def ref_hard_criterion(dose_map, target_mask):
    target_d = np.ravel(dose_map[target_mask])
    healthy_d = np.ravel(dose_map[~target_mask])
    sorted_t = np.sort(target_d)[::-1]
    v95 = float(np.sum(target_d >= 9.5) * 100.0 / len(target_d))
    d95 = float(sorted_t[int(0.95 * len(target_d))])
    dmax_t = float(np.max(target_d) * 100.0 / 10.0)
    dmax_h = float(np.max(healthy_d))
    return np.array([v95, d95, dmax_t, dmax_h], dtype=np.float64)


def compute_case_metrics(case, ref_beams_arr, ids, w):
    lab = np.asarray(case["lab"])
    ref_doses = np.einsum("n,snv->sv", w, ref_beams_arr[:, ids, :])
    T = ref_doses[:, lab == 0]
    B = ref_doses[:, lab == 1]
    E = ref_doses[:, lab == 2]

    cold = float(np.sqrt(np.mean(np.maximum(9.5 - T, 0.0) ** 2)))
    hot = float(np.sqrt(np.mean(np.maximum(T - 10.45, 0.0) ** 2)))
    T_cent = T - np.mean(T, axis=0, keepdims=True)
    motion = float(np.sqrt(np.mean(T_cent ** 2)))
    distal = float(np.sqrt(np.mean(B ** 2)))

    S = T.shape[0]
    M = T.shape[1]
    d95_idx = int(0.95 * M)
    per_scen = []
    for s in range(S):
        t_s, b_s, e_s = T[s], B[s], E[s]
        d95 = float(np.sort(t_s)[::-1][d95_idx])
        v95 = float(np.sum(t_s >= 9.5) * 100.0 / M)
        per_scen.append({
            "max_target": float(np.max(t_s)),
            "max_entrance": float(np.max(e_s)),
            "max_distal": float(np.max(b_s)),
            "d95": d95,
            "v95": v95,
        })

    return {
        "ref_doses": ref_doses,
        "cold": cold,
        "hot": hot,
        "motion": motion,
        "distal": distal,
        "max_target": max(x["max_target"] for x in per_scen),
        "max_entrance": max(x["max_entrance"] for x in per_scen),
        "max_distal": max(x["max_distal"] for x in per_scen),
        "min_d95": min(x["d95"] for x in per_scen),
        "min_v95": min(x["v95"] for x in per_scen),
        "per_scenario": per_scen,
    }

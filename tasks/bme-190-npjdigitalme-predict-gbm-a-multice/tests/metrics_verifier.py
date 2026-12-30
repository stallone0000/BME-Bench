"""Independent reference evaluator, geometry safeguards, and metric calculations."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

CEILINGS = {
    "Pooled": {
        "displacement": 0.162,
        "target_displacement": 0.166,
        "log_volume_change": 0.01598,
        "shape_strain": 0.01942,
        "two_way_transport": 0.02887,
    },
    "Motion": {
        "displacement": 0.139,
        "target_displacement": 0.135,
        "log_volume_change": 0.0147,
        "shape_strain": 0.0172,
        "two_way_transport": 0.02535,
    },
    "Distortion": {
        "displacement": 0.182,
        "target_displacement": 0.167,
        "log_volume_change": 0.01795,
        "shape_strain": 0.022,
        "two_way_transport": 0.0291,
    },
    "Resection": {
        "displacement": 0.142,
        "target_displacement": 0.157,
        "log_volume_change": 0.01425,
        "shape_strain": 0.01725,
        "two_way_transport": 0.02635,
    },
    "Compound": {
        "displacement": 0.194,
        "target_displacement": 0.206,
        "log_volume_change": 0.01752,
        "shape_strain": 0.02242,
        "two_way_transport": 0.0357,
    },
}


def ref_plans(
    core: np.ndarray, brain: np.ndarray, scores: np.ndarray, spacing: np.ndarray
) -> np.ndarray:
    """Exact reference Plan 0 (15 mm Euclidean margin) and Plan 1 (top-K with fallback)."""
    core_b = np.asarray(core, dtype=bool)
    brain_b = np.asarray(brain, dtype=bool)
    sp = np.asarray(spacing, dtype=np.float64)

    dist0 = distance_transform_edt(~core_b, sampling=sp)
    p0 = (dist0 <= 15.0) & brain_b
    k = int(p0.sum())

    p1 = np.zeros(brain_b.shape, dtype=bool)
    cand = np.flatnonzero(brain_b)
    n_cand = int(cand.size)
    if k > 0 and n_cand > 0:
        if k >= n_cand:
            p1.flat[cand] = True
        else:
            s32 = np.asarray(scores, dtype=np.float32)
            pos_in_brain = brain_b & (s32 > np.float32(0.0))
            n_pos = int(pos_in_brain.sum())
            if n_pos >= k:
                s_cand = s32.ravel()[cand]
                order = np.argsort(s_cand, kind="stable")
                chosen = cand[order[-k:]]
            else:
                d_pos = distance_transform_edt(~pos_in_brain, sampling=sp)
                d_max = float(d_pos.max())
                if d_max <= 0.0:
                    rank_grid = np.ones(brain_b.shape, dtype=np.float32)
                else:
                    rank_grid = (1.0 - d_pos / d_max).astype(np.float32)
                r_cand = rank_grid.ravel()[cand]
                order = np.argsort(r_cand, kind="stable")
                chosen = cand[order[-k:]]
            p1.flat[chosen] = True

    return np.stack([p0, p1], axis=0)


def ref_occupancy(mask: np.ndarray, field: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Pull trilinear occupancy sample of binary mask at i + field[i]/spacing, clipped to [0, 1]."""
    sp = np.asarray(spacing, dtype=np.float64)
    q = np.indices(mask.shape, dtype=np.float64) + np.moveaxis(
        np.asarray(field, dtype=np.float64) / sp, -1, 0
    )
    return map_coordinates(
        np.asarray(mask, dtype=np.float64), q, order=1, mode="nearest"
    ).clip(0.0, 1.0)


def ref_deposit(mask: np.ndarray, field: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Conservative clamped trilinear deposit of unit mask voxels at j + field[j]/spacing."""
    m = np.asarray(mask, dtype=bool)
    sp = np.asarray(spacing, dtype=np.float64)
    grid = np.argwhere(m)
    mass = np.zeros(m.shape, dtype=np.float64)
    if grid.size == 0:
        return mass
    shape_hi = np.array(m.shape, dtype=np.float64) - 1.0
    q = np.clip(grid + np.asarray(field[m], dtype=np.float64) / sp, 0.0, shape_hi)
    lo = np.floor(q).astype(np.int64)
    frac = q - lo
    hi_int = np.array(m.shape, dtype=np.int64) - 1
    for corner in np.ndindex(2, 2, 2):
        dest = np.minimum(lo + np.array(corner, dtype=np.int64), hi_int)
        weight = np.prod(np.where(corner, frac, 1.0 - frac), axis=1)
        np.add.at(mass, tuple(dest.T), weight)
    return mass


def ref_coverage(plan: np.ndarray, weights: np.ndarray) -> float:
    p = np.asarray(plan, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    denom = float(np.sum(w))
    if denom <= 0.0:
        return 1.0
    return float(np.sum(p * w) / denom)


def jacobian_and_strain(u: np.ndarray, spacing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute J(u) = det(I + Du) and trace-free Green-Lagrange strain S(u) on full grid."""
    u64 = np.asarray(u, dtype=np.float64)
    sp = np.asarray(spacing, dtype=np.float64)
    Du = np.empty(u64.shape[:3] + (3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(3):
            Du[..., a, b] = np.gradient(u64[..., a], sp[b], axis=b, edge_order=1)
    eye3 = np.eye(3, dtype=np.float64)
    F = eye3 + Du
    J = np.linalg.det(F)
    C = np.einsum("...ka,...kb->...ab", F, F)
    trC = C[..., 0, 0] + C[..., 1, 1] + C[..., 2, 2]
    S = 0.5 * (C - (trC / 3.0)[..., None, None] * eye3)
    return J, S


def min_tetrahedron_ratio(u: np.ndarray, spacing: np.ndarray) -> float:
    """Minimum mapped-to-original signed volume ratio across all 6 tetrahedra of every grid cell."""
    u64 = np.asarray(u, dtype=np.float64)
    sp = np.asarray(spacing, dtype=np.float64)
    S = u64.shape[:3]
    grid = np.indices(S, dtype=np.float64)
    X = np.moveaxis(grid * sp[:, None, None, None], 0, -1) + u64
    vol_e = float(sp[0] * sp[1] * sp[2])
    perms = (
        ((0, 1, 2), 1.0),
        ((0, 2, 1), -1.0),
        ((1, 0, 2), -1.0),
        ((1, 2, 0), 1.0),
        ((2, 0, 1), 1.0),
        ((2, 1, 0), -1.0),
    )

    def sl(off):
        return (
            slice(off[0], S[0] - 1 + off[0]),
            slice(off[1], S[1] - 1 + off[1]),
            slice(off[2], S[2] - 1 + off[2]),
        )

    v0 = X[sl((0, 0, 0))]
    min_r = np.inf
    for (a, b, c), sgn in perms:
        o1 = [0, 0, 0]
        o1[a] = 1
        o2 = o1.copy()
        o2[b] = 1
        o3 = o2.copy()
        o3[c] = 1
        v1 = X[sl(tuple(o1))]
        v2 = X[sl(tuple(o2))]
        v3 = X[sl(tuple(o3))]
        det_m = np.sum((v1 - v0) * np.cross(v2 - v1, v3 - v2), axis=-1)
        rmin = float((det_m / (sgn * vol_e)).min())
        if rmin < min_r:
            min_r = rmin
    return float(min_r)


def round_trip_rms(
    f: np.ndarray, g: np.ndarray, spacing: np.ndarray, brain: np.ndarray, support: np.ndarray
) -> float:
    f64 = np.asarray(f, dtype=np.float64)
    g64 = np.asarray(g, dtype=np.float64)
    sp = np.asarray(spacing, dtype=np.float64)
    S = f64.shape[:3]
    x_idx = np.indices(S, dtype=np.float64)

    q_f_idx = x_idx + np.moveaxis(f64 / sp, -1, 0)
    g_at_f = np.stack(
        [map_coordinates(g64[..., d], q_f_idx, order=1, mode="nearest") for d in range(3)],
        axis=-1,
    )
    mse_b = float(np.mean(np.sum((f64[brain] + g_at_f[brain]) ** 2, axis=-1)))

    q_g_idx = x_idx + np.moveaxis(g64 / sp, -1, 0)
    f_at_g = np.stack(
        [map_coordinates(f64[..., d], q_g_idx, order=1, mode="nearest") for d in range(3)],
        axis=-1,
    )
    mse_f = float(np.mean(np.sum((g64[support] + f_at_g[support]) ** 2, axis=-1)))
    return float(np.sqrt(0.5 * (mse_b + mse_f)))


def score_pair(out: dict, case: dict) -> dict:
    """Validate all output contracts, safeguards, audit identities, and accuracy metrics for one pair."""
    S = case["brain"].shape
    spacing = case["spacing"]
    brain = case["brain"]
    support = case["post"][0] > 0
    core = np.isin(case["baseline"], [1, 3])
    follow = case["follow"]
    f_star = case["f_star"]
    g_star = case["g_star"]

    failures = []

    required_keys = ("f", "g", "plans", "coverage", "volume_coverage", "mass")
    if not isinstance(out, dict) or any(k not in out for k in required_keys):
        return {"ok": False, "failures": ["missing_output_keys"]}

    for k in required_keys:
        arr = out[k]
        if not isinstance(arr, np.ndarray):
            return {"ok": False, "failures": [f"non_ndarray_{k}"]}
        if arr.dtype.kind not in ("f", "i", "u", "b"):
            return {"ok": False, "failures": [f"bad_dtype_{k}"]}
        if k in ("f", "g") and arr.dtype not in (np.float32, np.float64):
            failures.append(f"bad_field_dtype_{k}:{arr.dtype}")
        if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
            return {"ok": False, "failures": [f"nonfinite_{k}"]}

    f = np.asarray(out["f"], dtype=np.float64)
    g = np.asarray(out["g"], dtype=np.float64)
    plans_raw = out["plans"]
    cov = np.asarray(out["coverage"], dtype=np.float64)
    vcov = np.asarray(out["volume_coverage"], dtype=np.float64)
    mass = np.asarray(out["mass"], dtype=np.float64)

    if f.shape != S + (3,) or g.shape != S + (3,):
        return {"ok": False, "failures": ["bad_field_shape"]}
    if plans_raw.shape != (2,) + S or cov.shape != (2, 2) or vcov.shape != (2, 2) or mass.shape != (2,) + S:
        return {"ok": False, "failures": ["bad_output_shape"]}

    # Binary check on plans
    if not np.all(np.isin(plans_raw, [0, 1, False, True])):
        failures.append("plans_not_binary")
    plans_b = plans_raw.astype(bool)

    # Exact reference plans
    p_ref = ref_plans(core, brain, case["scores"], spacing)
    if not np.array_equal(plans_b, p_ref):
        failures.append("plans_mismatch_reference")

    # Max displacement safeguard
    max_disp = max(float(np.max(np.abs(f))), float(np.max(np.abs(g))))
    if max_disp > 19.2:
        failures.append(f"max_disp_gt_19.2:{max_disp:.4f}")

    # Jacobian & strain
    Jf, Sf = jacobian_and_strain(f, spacing)
    Jg, Sg = jacobian_and_strain(g, spacing)
    j_min = min(float(Jf.min()), float(Jg.min()))
    j_max = max(float(Jf.max()), float(Jg.max()))
    if j_min < 0.45 or j_max > 2.2:
        failures.append(f"jacobian_oob:[{j_min:.4f},{j_max:.4f}]")

    # Tetrahedral orientation (strictly positive everywhere)
    tet_f = min_tetrahedron_ratio(f, spacing)
    tet_g = min_tetrahedron_ratio(g, spacing)
    tet_min = min(tet_f, tet_g)
    if not (tet_min > 0.0):
        failures.append(f"tet_nonpositive:{tet_min:.6g}")

    # Round-trip RMS <= 0.038 mm
    rt = round_trip_rms(f, g, spacing, brain, support)
    if rt > 0.038:
        failures.append(f"round_trip_gt_0.038:{rt:.6f}")

    # Independent transport & audit consistency
    H0 = follow == 3
    H1 = np.isin(follow, [1, 3])
    H_list = [H0, H1]

    R_sub = [ref_occupancy(h, f, spacing) for h in H_list]
    M_sub = [ref_deposit(h, g, spacing) for h in H_list]
    U_sub = [ref_occupancy(p, g, spacing) for p in p_ref]
    V_sub = [ref_deposit(p, f, spacing) for p in p_ref]

    # Submitted mass nonnegativity, bin agreement <= 1e-9, total agreement <= 1e-9
    if float(mass.min()) < 0.0:
        failures.append("mass_negative")
    mass_bin_err = max(float(np.max(np.abs(mass[c] - M_sub[c]))) for c in range(2))
    mass_tot_err = max(abs(float(mass[c].sum()) - float(H_list[c].sum())) for c in range(2))
    if mass_bin_err > 1e-9:
        failures.append(f"mass_bin_err:{mass_bin_err:.3e}")
    if mass_tot_err > 1e-9:
        failures.append(f"mass_tot_err:{mass_tot_err:.3e}")

    # Recomputed coverage agreement <= 1e-7
    cov_re = np.array([[ref_coverage(plans_b[p], R_sub[c]) for c in range(2)] for p in range(2)])
    vcov_re = np.array([[ref_coverage(plans_b[p], M_sub[c]) for c in range(2)] for p in range(2)])
    cov_err = max(float(np.max(np.abs(cov - cov_re))), float(np.max(np.abs(vcov - vcov_re))))
    if cov_err > 1e-7:
        failures.append(f"cov_recompute_err:{cov_err:.3e}")

    # Duality check: sum(P M) = sum(H U) and sum(P R) = sum(H V) within 1e-9
    U_sub_p = [ref_occupancy(plans_b[p], g, spacing) for p in range(2)]
    V_sub_p = [ref_deposit(plans_b[p], f, spacing) for p in range(2)]
    dual_err = 0.0
    for p in range(2):
        for c in range(2):
            e1 = abs(float(np.sum(plans_b[p] * mass[c])) - float(np.sum(H_list[c] * U_sub_p[p])))
            e2 = abs(float(np.sum(plans_b[p] * R_sub[c])) - float(np.sum(H_list[c] * V_sub_p[p])))
            dual_err = max(dual_err, e1, e2)
    if dual_err > 1e-9:
        failures.append(f"duality_err:{dual_err:.3e}")

    # Accuracy metrics vs truth
    Jf_s, Sf_s = jacobian_and_strain(f_star, spacing)
    Jg_s, Sg_s = jacobian_and_strain(g_star, spacing)

    mse_f = float(np.mean(np.sum((f[brain] - f_star[brain]) ** 2, axis=-1)))
    mse_g = float(np.mean(np.sum((g[support] - g_star[support]) ** 2, axis=-1)))
    disp_rms = float(np.sqrt(0.5 * (mse_f + mse_g)))

    union_plan = p_ref[0] | p_ref[1]
    target_disp_rms = float(np.sqrt(np.mean(np.sum((f[union_plan] - f_star[union_plan]) ** 2, axis=-1))))

    if j_min > 0.0:
        mse_lj_f = float(np.mean((np.log(Jf[brain]) - np.log(Jf_s[brain])) ** 2))
        mse_lj_g = float(np.mean((np.log(Jg[support]) - np.log(Jg_s[support])) ** 2))
        log_vol_rms = float(np.sqrt(0.5 * (mse_lj_f + mse_lj_g)))
    else:
        log_vol_rms = float("inf")

    mse_st_f = float(np.mean(np.sum((Sf[brain] - Sf_s[brain]) ** 2, axis=(-2, -1))))
    mse_st_g = float(np.mean(np.sum((Sg[support] - Sg_s[support]) ** 2, axis=(-2, -1))))
    strain_rms = float(np.sqrt(0.5 * (mse_st_f + mse_st_g)))

    R_star = [ref_occupancy(h, f_star, spacing) for h in H_list]
    M_star = [ref_deposit(h, g_star, spacing) for h in H_list]
    U_star = [ref_occupancy(p, g_star, spacing) for p in p_ref]
    V_star = [ref_deposit(p, f_star, spacing) for p in p_ref]

    grids_sub = R_sub + M_sub + U_sub + V_sub
    grids_star = R_star + M_star + U_star + V_star
    rel_l1 = [
        float(np.sum(np.abs(ws - wt)) / np.sum(wt))
        for ws, wt in zip(grids_sub, grids_star)
    ]
    two_way_transport = float(np.mean(rel_l1))

    # Joint patient error: sqrt((E/0.045)^2 + (T/0.48)^2 + (D/0.40)^2) <= 1
    cov_star = np.array([[ref_coverage(p_ref[p], R_star[c]) for c in range(2)] for p in range(2)])
    vcov_star = np.array([[ref_coverage(p_ref[p], M_star[c]) for c in range(2)] for p in range(2)])
    cov_ref_sub = np.array([[ref_coverage(p_ref[p], R_sub[c]) for c in range(2)] for p in range(2)])
    vcov_ref_sub = np.array([[ref_coverage(p_ref[p], M_sub[c]) for c in range(2)] for p in range(2)])
    E_cov = max(
        float(np.max(np.abs(cov_ref_sub - cov_star))),
        float(np.max(np.abs(vcov_ref_sub - vcov_star))),
    )
    joint_err = float(
        np.sqrt((E_cov / 0.045) ** 2 + (target_disp_rms / 0.48) ** 2 + (disp_rms / 0.40) ** 2)
    )
    if joint_err > 1.0:
        failures.append(f"joint_err_gt_1:{joint_err:.4f}")

    return {
        "ok": len(failures) == 0,
        "failures": failures,
        "metrics": {
            "displacement": disp_rms,
            "target_displacement": target_disp_rms,
            "log_volume_change": log_vol_rms,
            "shape_strain": strain_rms,
            "two_way_transport": two_way_transport,
        },
        "safeguards": {
            "max_disp": max_disp,
            "j_min": j_min,
            "j_max": j_max,
            "tet_min": tet_min,
            "round_trip": rt,
            "E_cov": E_cov,
            "joint_err": joint_err,
            "mass_bin_err": mass_bin_err,
            "mass_tot_err": mass_tot_err,
            "cov_err": cov_err,
            "dual_err": dual_err,
        },
    }

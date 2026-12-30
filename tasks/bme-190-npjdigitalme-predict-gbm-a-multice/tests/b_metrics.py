"""Independent reference metrics and physical safeguards from CONTRACT.md."""
from itertools import permutations
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

CEILINGS = {
    "Pooled": {
        "displacement_mm": 0.162,
        "target_displacement_mm": 0.166,
        "log_volume_change": 0.01598,
        "shear": 0.01942,
        "recurrence_transport": 0.02887
    },
    "Motion": {
        "displacement_mm": 0.139,
        "target_displacement_mm": 0.135,
        "log_volume_change": 0.0147,
        "shear": 0.0172,
        "recurrence_transport": 0.02535
    },
    "Distortion": {
        "displacement_mm": 0.182,
        "target_displacement_mm": 0.167,
        "log_volume_change": 0.01795,
        "shear": 0.022,
        "recurrence_transport": 0.0291
    },
    "Resection": {
        "displacement_mm": 0.142,
        "target_displacement_mm": 0.157,
        "log_volume_change": 0.01425,
        "shear": 0.01725,
        "recurrence_transport": 0.02635
    },
    "Compound": {
        "displacement_mm": 0.194,
        "target_displacement_mm": 0.206,
        "log_volume_change": 0.01752,
        "shear": 0.02242,
        "recurrence_transport": 0.0357
    }
}

SAFEGUARD_MAX_DISP_MM = 19.2
SAFEGUARD_J_MIN = 0.45
SAFEGUARD_J_MAX = 2.2
SAFEGUARD_ROUND_TRIP_MM = 0.038
SAFEGUARD_MAX_COV_ERR = 0.045
SAFEGUARD_TARGET_MM = 0.48
SAFEGUARD_GLOBAL_MM = 0.40
TOL_COVERAGE_CONSISTENCY = 1e-7
TOL_MASS_CONSISTENCY = 1e-9
TOL_REPLAY_FIELD_MM = 1e-6


def reference_standard_plan(core: np.ndarray, brain: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Plan 0: brain voxels at physical Euclidean centre distance <= 15 mm from any core voxel."""
    core_b = np.asarray(core, dtype=bool)
    brain_b = np.asarray(brain, dtype=bool)
    sp = np.asarray(spacing, dtype=np.float64)
    dist = distance_transform_edt(~core_b, sampling=sp)
    return (dist <= 15.0) & brain_b


def reference_topk_plan(
    scores: np.ndarray, k: int, brain: np.ndarray, spacing: np.ndarray
) -> np.ndarray:
    """Plan 1: K highest-score brain voxels, with float32(1 - d/D) physical distance fallback."""
    brain_b = np.asarray(brain, dtype=bool)
    sp = np.asarray(spacing, dtype=np.float64)
    sc = np.asarray(scores, dtype=np.float32)
    out = np.zeros(brain_b.shape, dtype=bool)
    k = int(k)
    if k <= 0:
        return out
    candidates = np.flatnonzero(brain_b)
    if k >= candidates.size:
        out.flat[candidates] = True
        return out

    pos_in_brain = brain_b & (sc > 0.0)
    if int(pos_in_brain.sum()) >= k:
        rank_vals = sc.flat[candidates]
    else:
        if pos_in_brain.all():
            fade = np.ones(brain_b.shape, dtype=np.float32)
        else:
            d = distance_transform_edt(~pos_in_brain, sampling=sp).astype(np.float64)
            D = float(d.max())
            if D <= 0.0:
                fade = np.ones(brain_b.shape, dtype=np.float32)
            else:
                fade = np.float32(1.0 - d / D)
        rank_vals = fade.flat[candidates]

    # Stable ascending argsort keeps larger C-order flat index later -> selected by [-k:]
    order = np.argsort(rank_vals, kind="stable")
    chosen = candidates[order[-k:]]
    out.flat[chosen] = True
    return out


def reference_plans(
    core: np.ndarray, brain: np.ndarray, scores: np.ndarray, spacing: np.ndarray
) -> np.ndarray:
    p0 = reference_standard_plan(core, brain, spacing)
    p1 = reference_topk_plan(scores, int(p0.sum()), brain, spacing)
    return np.stack([p0, p1], axis=0)


def reference_occupancy(mask: np.ndarray, f: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Baseline occupancy R at baseline index i = trilinear sample of H at i + f[i]/spacing, clipped to [0, 1]."""
    m = np.asarray(mask, dtype=np.float64)
    sp = np.asarray(spacing, dtype=np.float64)
    f64 = np.asarray(f, dtype=np.float64)
    q = np.indices(m.shape, dtype=np.float64) + np.moveaxis(f64 / sp, -1, 0)
    return map_coordinates(m, q, order=1, mode="nearest").clip(0.0, 1.0)


def reference_deposit(mask: np.ndarray, g: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Follow-up volume M depositing each unit H[j] at clamped j + g[j]/spacing in baseline index space."""
    m = np.asarray(mask, dtype=bool)
    sp = np.asarray(spacing, dtype=np.float64)
    g64 = np.asarray(g, dtype=np.float64)
    shape = np.array(m.shape, dtype=np.float64)
    mass = np.zeros(m.shape, dtype=np.float64)
    grid = np.argwhere(m)
    if grid.size == 0:
        return mass
    q = np.clip(grid.astype(np.float64) + g64[m] / sp, 0.0, shape - 1.0)
    lo = np.floor(q).astype(np.int64)
    frac = q - lo
    hi_lim = np.array(m.shape, dtype=np.int64) - 1
    for c0 in (0, 1):
        w0 = frac[:, 0] if c0 else (1.0 - frac[:, 0])
        i0 = np.minimum(lo[:, 0] + c0, hi_lim[0])
        for c1 in (0, 1):
            w01 = w0 * (frac[:, 1] if c1 else (1.0 - frac[:, 1]))
            i1 = np.minimum(lo[:, 1] + c1, hi_lim[1])
            for c2 in (0, 1):
                w = w01 * (frac[:, 2] if c2 else (1.0 - frac[:, 2]))
                i2 = np.minimum(lo[:, 2] + c2, hi_lim[2])
                np.add.at(mass, (i0, i1, i2), w)
    return mass


def reference_coverage(weights: np.ndarray, plan: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64)
    p = np.asarray(plan, dtype=np.float64)
    denom = float(np.sum(w))
    if denom <= 0.0:
        return 1.0
    return float(np.sum(w * p) / denom)


def reference_coverage_matrix(plans: np.ndarray, weights_list) -> np.ndarray:
    return np.array(
        [[reference_coverage(w, plans[r]) for w in weights_list] for r in range(2)],
        dtype=np.float64,
    )


def compute_jacobian_det(u: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """J(u) = det(I + Du) using centred interior differences and 1st-order one-sided face differences."""
    u64 = np.asarray(u, dtype=np.float64)
    sp = np.asarray(spacing, dtype=np.float64)
    shape = u64.shape[:3]
    F = np.empty(shape + (3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(3):
            F[..., a, b] = np.gradient(u64[..., a], sp[b], axis=b, edge_order=1)
        F[..., a, a] += 1.0
    return np.linalg.det(F)


def min_kuhn_tetrahedra_ratio(u: np.ndarray, spacing: np.ndarray) -> float:
    """Minimum det(mapped edges) / det(original edges) over all cells and all 6 Kuhn tetrahedra."""
    u64 = np.asarray(u, dtype=np.float64)
    sp = np.asarray(spacing, dtype=np.float64)
    shape = u64.shape[:3]
    idx = np.indices(shape, dtype=np.float64).transpose(1, 2, 3, 0)
    phi = idx * sp + u64  # physical mapped coordinates, shape (*S, 3)

    s0, s1, s2 = shape[0] - 1, shape[1] - 1, shape[2] - 1
    # Extract the 8 corners of every elementary cell: corners[(c0,c1,c2)] has shape (s0, s1, s2, 3)
    corners = {}
    for c0 in (0, 1):
        sl0 = slice(c0, c0 + s0)
        for c1 in (0, 1):
            sl1 = slice(c1, c1 + s1)
            for c2 in (0, 1):
                sl2 = slice(c2, c2 + s2)
                corners[(c0, c1, c2)] = phi[sl0, sl1, sl2, :]

    vol_orig = float(sp[0] * sp[1] * sp[2])
    min_ratio = np.inf
    for perm in permutations((0, 1, 2)):
        # Parity of permutation
        inversions = sum(
            1 for i in range(3) for j in range(i + 1, 3) if perm[i] > perm[j]
        )
        sign = -1.0 if (inversions % 2) else 1.0
        v0 = (0, 0, 0)
        c = [0, 0, 0]
        c[perm[0]] = 1
        v1 = tuple(c)
        c[perm[1]] = 1
        v2 = tuple(c)
        c[perm[2]] = 1
        v3 = tuple(c)

        m1 = corners[v1] - corners[v0]
        m2 = corners[v2] - corners[v1]
        m3 = corners[v3] - corners[v2]
        # Scalar triple product det([m1, m2, m3]) = m1 . (m2 x m3)
        det_mapped = np.sum(m1 * np.cross(m2, m3), axis=-1)
        ratio = det_mapped / (sign * vol_orig)
        cur_min = float(np.min(ratio))
        if cur_min < min_ratio:
            min_ratio = cur_min
    return float(min_ratio)


def sample_vector_field_trilinear(field: np.ndarray, coords_idx: np.ndarray) -> np.ndarray:
    """Sample a 3D vector field (*S, 3) componentwise at continuous index coords (3, *S)."""
    f64 = np.asarray(field, dtype=np.float64)
    out = np.empty(f64.shape, dtype=np.float64)
    for d in range(3):
        out[..., d] = map_coordinates(f64[..., d], coords_idx, order=1, mode="nearest")
    return out


def compute_round_trip_rms(
    f: np.ndarray, g: np.ndarray, brain: np.ndarray, post0_pos: np.ndarray, spacing: np.ndarray
) -> float:
    """Two-direction RMS of round-trip residuals f(x)+g(x+f(x)) and g(y)+f(y+g(y))."""
    f64 = np.asarray(f, dtype=np.float64)
    g64 = np.asarray(g, dtype=np.float64)
    sp = np.asarray(spacing, dtype=np.float64)
    shape = f64.shape[:3]
    idx = np.indices(shape, dtype=np.float64)

    q_f = idx + np.moveaxis(f64 / sp, -1, 0)
    g_at_xf = sample_vector_field_trilinear(g64, q_f)
    res_f = f64 + g_at_xf
    mse_f = float(np.mean(np.sum(res_f[brain] ** 2, axis=-1)))

    q_g = idx + np.moveaxis(g64 / sp, -1, 0)
    f_at_yg = sample_vector_field_trilinear(f64, q_g)
    res_g = g64 + f_at_yg
    mse_g = float(np.mean(np.sum(res_g[post0_pos] ** 2, axis=-1)))

    return float(np.sqrt(0.5 * (mse_f + mse_g)))


def shape_strain(u, sp, mask):
    # Trace-free Green-Lagrange strain, insensitive to rigid rotations.
    F = np.stack(np.gradient(u, *sp, axis=(0,1,2)), -1)[mask] + np.eye(3)
    C = np.swapaxes(F, 1, 2) @ F
    return .5 * (C - np.trace(C, axis1=1, axis2=2)[:,None,None]*np.eye(3)/3)


def evaluate_pair(
    out: dict,
    f_true: np.ndarray,
    g_true: np.ndarray,
    plans_true: np.ndarray,
    brain: np.ndarray,
    post0_pos: np.ndarray,
    follow: np.ndarray,
    spacing: np.ndarray,
) -> dict:
    """Evaluate one submitted pair output against truth and all contract safeguards."""
    sp = np.asarray(spacing, dtype=np.float64)
    shape = brain.shape
    errors = []

    required_keys = ("f", "g", "plans", "coverage", "volume_coverage", "mass")
    for k in required_keys:
        if k not in out:
            errors.append(f"missing output key: {k}")
    if errors:
        return {"ok": False, "errors": errors}

    f = out["f"]
    g = out["g"]
    plans = out["plans"]
    cov = out["coverage"]
    vol_cov = out["volume_coverage"]
    mass = out["mass"]

    # Type, finiteness, and shape checks
    for name, arr, exp_shape, allow_bool in [
        ("f", f, shape + (3,), False),
        ("g", g, shape + (3,), False),
        ("plans", plans, (2,) + shape, True),
        ("coverage", cov, (2, 2), False),
        ("volume_coverage", vol_cov, (2, 2), False),
        ("mass", mass, (2,) + shape, False),
    ]:
        if not isinstance(arr, np.ndarray):
            errors.append(f"{name} is not a NumPy ndarray")
            continue
        if arr.shape != exp_shape:
            errors.append(f"{name} shape {arr.shape} != expected {exp_shape}")
        if name in ("f", "g"):
            if arr.dtype not in (np.float32, np.float64):
                errors.append(f"{name} dtype {arr.dtype} not float32/float64")
        else:
            valid_kind = arr.dtype.kind in ("f", "i", "u", "b") if allow_bool else arr.dtype.kind in ("f", "i", "u")
            if not valid_kind:
                errors.append(f"{name} invalid dtype {arr.dtype}")
        if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
            errors.append(f"{name} contains non-finite values")

    if errors:
        return {"ok": False, "errors": errors}

    # Check plans binary and exact equality with truth plans
    allowed_bin = np.isin(plans, [0, 1, 0.0, 1.0, False, True])
    if not np.all(allowed_bin):
        errors.append("plans contains non-binary values")
    plans_b = plans.astype(bool)
    plans_exact = bool(np.array_equal(plans_b, plans_true))
    if not plans_exact:
        p0_diff = int(np.sum(plans_b[0] != plans_true[0]))
        p1_diff = int(np.sum(plans_b[1] != plans_true[1]))
        errors.append(f"plans mismatch (plan0_diff={p0_diff}, plan1_diff={p1_diff})")

    f64 = np.asarray(f, dtype=np.float64)
    g64 = np.asarray(g, dtype=np.float64)
    ft64 = np.asarray(f_true, dtype=np.float64)
    gt64 = np.asarray(g_true, dtype=np.float64)

    # Magnitude safeguard
    max_mag = float(max(np.max(np.abs(f64)), np.max(np.abs(g64))))
    if max_mag > SAFEGUARD_MAX_DISP_MM:
        errors.append(f"max displacement magnitude {max_mag:.6f} > {SAFEGUARD_MAX_DISP_MM}")

    # Jacobian bounds safeguard (every grid point including exterior)
    Jf = compute_jacobian_det(f64, sp)
    Jg = compute_jacobian_det(g64, sp)
    j_min = float(min(np.min(Jf), np.min(Jg)))
    j_max = float(max(np.max(Jf), np.max(Jg)))
    if j_min < SAFEGUARD_J_MIN or j_max > SAFEGUARD_J_MAX:
        errors.append(f"Jacobian out of bounds [{j_min:.6f}, {j_max:.6f}] not in [{SAFEGUARD_J_MIN}, {SAFEGUARD_J_MAX}]")

    # Strict Kuhn 6-tetrahedra orientation safeguard (every cell including exterior)
    tet_f = min_kuhn_tetrahedra_ratio(f64, sp)
    tet_g = min_kuhn_tetrahedra_ratio(g64, sp)
    min_tet = float(min(tet_f, tet_g))
    if not (min_tet > 0.0):
        errors.append(f"non-positive tetrahedron orientation min_ratio={min_tet:.6e}")

    # Round-trip residual safeguard
    rt_rms = compute_round_trip_rms(f64, g64, brain, post0_pos, sp)
    if rt_rms > SAFEGUARD_ROUND_TRIP_MM:
        errors.append(f"round-trip RMS {rt_rms:.6f} > {SAFEGUARD_ROUND_TRIP_MM}")

    # Recompute occupancy R and deposited mass M from submitted fields and truth fields
    masks = [follow == 3, np.isin(follow, [1, 3])]
    R_sub = [reference_occupancy(m, f64, sp) for m in masks]
    M_sub = [reference_deposit(m, g64, sp) for m in masks]
    R_true = [reference_occupancy(m, ft64, sp) for m in masks]
    M_true = [reference_deposit(m, gt64, sp) for m in masks]

    # Consistency checks for returned mass & coverages
    mass64 = np.asarray(mass, dtype=np.float64)
    if float(np.min(mass64)) < 0.0:
        errors.append(f"returned mass has negative entries min={float(np.min(mass64)):.6e}")
    mass_bin_err = float(max(np.max(np.abs(mass64[c] - M_sub[c])) for c in range(2)))
    mass_tot_err = float(max(abs(float(np.sum(mass64[c])) - float(np.sum(masks[c]))) for c in range(2)))
    if mass_bin_err > TOL_MASS_CONSISTENCY:
        errors.append(f"mass bin inconsistency {mass_bin_err:.3e} > {TOL_MASS_CONSISTENCY}")
    if mass_tot_err > TOL_MASS_CONSISTENCY:
        errors.append(f"mass conservation inconsistency {mass_tot_err:.3e} > {TOL_MASS_CONSISTENCY}")

    cov_recomp = reference_coverage_matrix(plans_b, R_sub)
    vol_cov_recomp = reference_coverage_matrix(plans_b, M_sub)
    cov_cons_err = float(
        max(
            np.max(np.abs(np.asarray(cov, dtype=np.float64) - cov_recomp)),
            np.max(np.abs(np.asarray(vol_cov, dtype=np.float64) - vol_cov_recomp)),
        )
    )
    if cov_cons_err > TOL_COVERAGE_CONSISTENCY:
        errors.append(f"coverage consistency error {cov_cons_err:.3e} > {TOL_COVERAGE_CONSISTENCY}")

    # Coverage accuracy safeguard (compare C(P, W) vs C(P, W*) across all 8 entries)
    cov_true = reference_coverage_matrix(plans_b, R_true)
    vol_cov_true = reference_coverage_matrix(plans_b, M_true)
    max_cov_err = float(
        max(
            np.max(np.abs(cov_recomp - cov_true)),
            np.max(np.abs(vol_cov_recomp - vol_cov_true)),
        )
    )
    # Five primary accuracy metrics
    mse_f = float(np.mean(np.sum((f64[brain] - ft64[brain]) ** 2, axis=-1)))
    mse_g = float(np.mean(np.sum((g64[post0_pos] - gt64[post0_pos]) ** 2, axis=-1)))
    disp_mm = float(np.sqrt(0.5 * (mse_f + mse_g)))

    union_plan = plans_true[0] | plans_true[1]
    target_disp_mm = float(np.sqrt(np.mean(np.sum((f64[union_plan] - ft64[union_plan]) ** 2, axis=-1))))

    # Every patient must be inside the joint localization/coverage envelope.
    patient_risk = float(np.sqrt((max_cov_err/SAFEGUARD_MAX_COV_ERR)**2
                            + (target_disp_mm/SAFEGUARD_TARGET_MM)**2
                            + (disp_mm/SAFEGUARD_GLOBAL_MM)**2))
    if patient_risk > 1:
        errors.append(f"patient risk {patient_risk:.6g} exceeds one")

    Jf_true = compute_jacobian_det(ft64, sp)
    Jg_true = compute_jacobian_det(gt64, sp)
    if j_min > 0.0:
        log_f_mse = float(np.mean((np.log(Jf[brain]) - np.log(Jf_true[brain])) ** 2))
        log_g_mse = float(np.mean((np.log(Jg[post0_pos]) - np.log(Jg_true[post0_pos])) ** 2))
        log_vol = float(np.sqrt(0.5 * (log_f_mse + log_g_mse)))
    else:
        log_vol = float("inf")

    shear = np.sqrt(.5 * sum(np.mean(np.sum(
        (shape_strain(u, sp, m)-shape_strain(v, sp, m))**2, axis=(1,2)))
        for u,v,m in ((f64,ft64,brain), (g64,gt64,post0_pos))))

    rel_l1s = []
    for W_s, W_t in [(R_sub[0], R_true[0]), (R_sub[1], R_true[1]), (M_sub[0], M_true[0]), (M_sub[1], M_true[1])]:
        denom = float(np.sum(W_t))
        rel_l1s.append(float(np.sum(np.abs(W_s - W_t)) / denom))
    # Transport the committed targets into follow-up coordinates too.
    # Each of the two adjoint pairs must agree on the intersection mass.
    for row, plan in enumerate(plans_true):
        occupied = reference_occupancy(plan, g64, sp)
        volume = reference_deposit(plan, f64, sp)
        for sub, exact in ((occupied,reference_occupancy(plan,gt64,sp)),
                           (volume,reference_deposit(plan,ft64,sp))):
            rel_l1s.append(float(np.sum(np.abs(sub-exact))/np.sum(exact)))
        for col, mask in enumerate(masks):
            err = max(abs(np.sum(occupied[mask])-np.sum(M_sub[col][plan])),
                      abs(np.sum(volume[mask])-np.sum(R_sub[col][plan])))
            if err > TOL_MASS_CONSISTENCY:
                errors.append(f"adjoint intersection mismatch {row},{col}: {err}")
    rec_transport = float(np.mean(rel_l1s))

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "metrics": {
            "displacement_mm": disp_mm,
            "target_displacement_mm": target_disp_mm,
            "log_volume_change": log_vol,
            "shear": float(shear),
            "recurrence_transport": rec_transport,
        },
        "safeguards": {
            "plans_exact": plans_exact,
            "max_mag_mm": max_mag,
            "j_min": j_min,
            "j_max": j_max,
            "min_tet_ratio": min_tet,
            "round_trip_mm": rt_rms,
            "max_cov_err": max_cov_err,
            "patient_risk": patient_risk,
            "cov_cons_err": cov_cons_err,
            "mass_bin_err": mass_bin_err,
            "mass_tot_err": mass_tot_err,
        },
    }

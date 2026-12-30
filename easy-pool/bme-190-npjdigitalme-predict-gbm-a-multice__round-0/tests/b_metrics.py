"""Independent exact mathematical metrics & geometry verification per CONTRACT.md."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates


def trilinear_sample_scalar(arr: np.ndarray, q_vox: np.ndarray, clip01: bool = False) -> np.ndarray:
    """Sample a 3D scalar field at continuous voxel coords (3, *S) using float64 trilinear + edge clamp."""
    out = map_coordinates(np.asarray(arr, dtype=np.float64), np.asarray(q_vox, dtype=np.float64),
                          order=1, mode="nearest")
    if clip01:
        out = np.clip(out, 0.0, 1.0)
    return out


def trilinear_sample_vector(field: np.ndarray, pos_mm: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Sample a 3D vector field (*S, 3) at physical coordinates pos_mm (*S, 3) componentwise."""
    u = np.asarray(field, dtype=np.float64)
    sp = np.asarray(spacing, dtype=np.float64)
    q = np.moveaxis(np.asarray(pos_mm, dtype=np.float64) / sp, -1, 0)
    out = np.empty(pos_mm.shape, dtype=np.float64)
    for a in range(3):
        out[..., a] = map_coordinates(u[..., a], q, order=1, mode="nearest")
    return out


def jacobian_det(field: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Compute det(I + Du) everywhere using centred interior diffs and 1st-order face diffs."""
    u = np.asarray(field, dtype=np.float64)
    sp = np.asarray(spacing, dtype=np.float64)
    shape = u.shape[:3]
    M = np.empty(shape + (3, 3), dtype=np.float64)
    for b in range(3):
        d = np.empty_like(u)
        sl_hi = [slice(None)] * 4
        sl_lo = [slice(None)] * 4
        sl_mid = [slice(None)] * 4
        sl_hi[b] = slice(2, None)
        sl_lo[b] = slice(0, -2)
        sl_mid[b] = slice(1, -1)
        d[tuple(sl_mid)] = (u[tuple(sl_hi)] - u[tuple(sl_lo)]) / (2.0 * sp[b])

        sl0 = [slice(None)] * 4
        sl1 = [slice(None)] * 4
        sl0[b] = 0
        sl1[b] = 1
        d[tuple(sl0)] = (u[tuple(sl1)] - u[tuple(sl0)]) / sp[b]

        slm1 = [slice(None)] * 4
        slm2 = [slice(None)] * 4
        slm1[b] = -1
        slm2[b] = -2
        d[tuple(slm1)] = (u[tuple(slm1)] - u[tuple(slm2)]) / sp[b]

        M[..., :, b] = d

    M[..., 0, 0] += 1.0
    M[..., 1, 1] += 1.0
    M[..., 2, 2] += 1.0
    return (
        M[..., 0, 0] * (M[..., 1, 1] * M[..., 2, 2] - M[..., 1, 2] * M[..., 2, 1])
        - M[..., 0, 1] * (M[..., 1, 0] * M[..., 2, 2] - M[..., 1, 2] * M[..., 2, 0])
        + M[..., 0, 2] * (M[..., 1, 0] * M[..., 2, 1] - M[..., 1, 1] * M[..., 2, 0])
    )


def round_trip_rms(
    f: np.ndarray,
    g: np.ndarray,
    spacing: np.ndarray,
    mask_f: np.ndarray,
    mask_g: np.ndarray,
) -> float:
    """Two-direction RMS of physical round-trip residuals f(x)+g(x+f(x)) and g(y)+f(y+g(y))."""
    f64 = np.asarray(f, dtype=np.float64)
    g64 = np.asarray(g, dtype=np.float64)
    sp = np.asarray(spacing, dtype=np.float64)
    grid_mm = np.indices(f64.shape[:3], dtype=np.float64).transpose(1, 2, 3, 0) * sp

    rf = f64 + trilinear_sample_vector(g64, grid_mm + f64, sp)
    rg = g64 + trilinear_sample_vector(f64, grid_mm + g64, sp)

    mse_f = float(np.mean(np.sum(rf[mask_f] ** 2, axis=-1)))
    mse_g = float(np.mean(np.sum(rg[mask_g] ** 2, axis=-1)))
    return float(np.sqrt(0.5 * (mse_f + mse_g)))


def reference_plans(
    core: np.ndarray,
    brain: np.ndarray,
    scores: np.ndarray,
    spacing: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact ground-truth Plan 0 (15 mm physical Euclidean) and Plan 1 (top-K with fade & tie-break)."""
    core_b = np.asarray(core, dtype=bool)
    brain_b = np.asarray(brain, dtype=bool)
    sp = np.asarray(spacing, dtype=np.float64)

    dist_core = distance_transform_edt(~core_b, sampling=sp)
    plan0 = (dist_core <= 15.0) & brain_b
    K = int(plan0.sum())

    candidates = np.flatnonzero(brain_b)
    s = np.asarray(scores, dtype=np.float32)
    s_cand = s.flat[candidates]
    n_pos = int(np.sum(s_cand > 0))

    if n_pos >= K:
        rank_cand = s_cand
    else:
        pos_mask = (s > 0) & brain_b
        if pos_mask.all():
            rank_cand = np.ones(candidates.size, dtype=np.float32)
        else:
            d = distance_transform_edt(~pos_mask, sampling=sp)
            D = float(d.max())
            if D > 0.0:
                fade = (1.0 - (d / D)).astype(np.float32)
            else:
                fade = np.zeros(d.shape, dtype=np.float32)
            fade[pos_mask] = np.float32(1.0)
            rank_cand = fade.flat[candidates]

    # Stable ascending sort keeps ascending C-order flat index on ties,
    # so taking the last K strictly favors larger C-order flat index.
    order = np.argsort(rank_cand, kind="stable")
    chosen = candidates[order[-K:]]
    plan1 = np.zeros(brain_b.shape, dtype=bool)
    plan1.flat[chosen] = True
    return plan0, plan1


def transport_recurrence(
    follow: np.ndarray,
    f: np.ndarray,
    spacing: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Transport follow==3 and follow in {1,3} onto baseline grid via exact trilinear clamp."""
    f64 = np.asarray(f, dtype=np.float64)
    sp = np.asarray(spacing, dtype=np.float64)
    q = np.indices(follow.shape, dtype=np.float64) + np.moveaxis(f64 / sp, -1, 0)
    r0 = trilinear_sample_scalar((follow == 3).astype(np.float64), q, clip01=True)
    r1 = trilinear_sample_scalar(np.isin(follow, [1, 3]).astype(np.float64), q, clip01=True)
    return r0, r1


def compute_coverage(plans_bool: tuple[np.ndarray, np.ndarray], transported: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Compute exact (2, 2) coverage matrix C(P, R) in float64."""
    cov = np.empty((2, 2), dtype=np.float64)
    for pi, p in enumerate(plans_bool):
        pf = np.asarray(p, dtype=np.float64)
        for ri, r in enumerate(transported):
            denom = float(np.sum(r))
            if denom <= 0.0:
                cov[pi, ri] = 1.0
            else:
                cov[pi, ri] = float(np.sum(pf * r) / denom)
    return cov


def evaluate_pair_metrics(
    f: np.ndarray,
    g: np.ndarray,
    f_star: np.ndarray,
    g_star: np.ndarray,
    spacing: np.ndarray,
    brain: np.ndarray,
    post0: np.ndarray,
    follow: np.ndarray,
    plan0_true: np.ndarray,
    plan1_true: np.ndarray,
) -> dict:
    """Compute all 4 quantitative metrics and all per-pair safeguard statistics."""
    f64 = np.asarray(f, dtype=np.float64)
    g64 = np.asarray(g, dtype=np.float64)
    fs64 = np.asarray(f_star, dtype=np.float64)
    gs64 = np.asarray(g_star, dtype=np.float64)
    sp = np.asarray(spacing, dtype=np.float64)

    mask_f = np.asarray(brain, dtype=bool)
    mask_g = np.asarray(post0) > 0
    union_plans = plan0_true | plan1_true

    # 1. Two-direction RMS displacement
    mse_f = float(np.mean(np.sum((f64[mask_f] - fs64[mask_f]) ** 2, axis=-1)))
    mse_g = float(np.mean(np.sum((g64[mask_g] - gs64[mask_g]) ** 2, axis=-1)))
    disp_mm = float(np.sqrt(0.5 * (mse_f + mse_g)))

    # 2. Target displacement over union of the two plans
    target_disp_mm = float(np.sqrt(np.mean(np.sum((f64[union_plans] - fs64[union_plans]) ** 2, axis=-1))))

    # 3. Jacobians & log volume change
    jf = jacobian_det(f64, sp)
    jg = jacobian_det(g64, sp)
    jfs = jacobian_det(fs64, sp)
    jgs = jacobian_det(gs64, sp)

    min_j = float(min(jf.min(), jg.min()))
    max_j = float(max(jf.max(), jg.max()))
    max_abs_disp = float(max(np.max(np.abs(f64)), np.max(np.abs(g64))))

    if min_j > 0.0:
        ljf = np.log(jf)
        ljg = np.log(jg)
        ljfs = np.log(jfs)
        ljgs = np.log(jgs)
        mse_lj_f = float(np.mean((ljf[mask_f] - ljfs[mask_f]) ** 2))
        mse_lj_g = float(np.mean((ljg[mask_g] - ljgs[mask_g]) ** 2))
        log_vol = float(np.sqrt(0.5 * (mse_lj_f + mse_lj_g)))
    else:
        log_vol = float("inf")

    # 4. Recurrence transport & coverage
    r0, r1 = transport_recurrence(follow, f64, sp)
    r0s, r1s = transport_recurrence(follow, fs64, sp)
    e0 = float(np.sum(np.abs(r0 - r0s)) / np.sum(r0s))
    e1 = float(np.sum(np.abs(r1 - r1s)) / np.sum(r1s))
    rec_transport = 0.5 * (e0 + e1)

    cov_from_f = compute_coverage((plan0_true, plan1_true), (r0, r1))
    cov_true = compute_coverage((plan0_true, plan1_true), (r0s, r1s))
    cov_max_diff = float(np.max(np.abs(cov_from_f - cov_true)))

    rt_rms = round_trip_rms(f64, g64, sp, mask_f, mask_g)

    return {
        "disp_mm": disp_mm,
        "target_disp_mm": target_disp_mm,
        "log_vol": log_vol,
        "rec_transport": rec_transport,
        "round_trip_mm": rt_rms,
        "min_j": min_j,
        "max_j": max_j,
        "max_abs_disp_mm": max_abs_disp,
        "cov_from_f": cov_from_f,
        "cov_true": cov_true,
        "cov_max_diff": cov_max_diff,
    }

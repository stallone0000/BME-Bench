"""Independent float64 scorer for all 6 CONTRACT.md metrics + upstream equivalence check."""
import math
import numpy as np
from scipy.spatial import cKDTree


def tail_mean(values):
    """Arithmetic mean of the largest ceil(N/20) entries counting ties with multiplicity."""
    flat = np.asarray(values, dtype=np.float64).ravel()
    n = flat.size
    if n == 0:
        return 0.0
    k = int(math.ceil(n / 20.0))
    if k >= n:
        return float(np.mean(flat))
    part = np.partition(flat, n - k)
    return float(np.mean(part[n - k:]))


def _polar_to_xyz(r, z_start=0):
    """Convert radii (Z_sub, A) to 3D points (Z_sub, A, 3) with z = 3*(z_start + i)."""
    zs, a = r.shape
    theta = 2.0 * np.pi * np.arange(a, dtype=np.float64) / a
    ct = np.cos(theta)[None, :]
    st = np.sin(theta)[None, :]
    z_col = np.broadcast_to((3.0 * (z_start + np.arange(zs, dtype=np.float64)))[:, None], (zs, a))
    return np.stack((r * ct, r * st, z_col), axis=-1)


def _polygon_area_slices(r_neck):
    """Enclosed straight-edge polygon area per neck plane (float64)."""
    _, a = r_neck.shape
    theta = 2.0 * np.pi * np.arange(a, dtype=np.float64) / a
    x = r_neck * np.cos(theta)[None, :]
    y = r_neck * np.sin(theta)[None, :]
    return 0.5 * np.sum(x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1), axis=1)


def _course_clearances(r_seq, target, z, a):
    """Signed 3D target clearance C on planes 4..Z-5 and bilateral arcs |cos th| > 0.60."""
    theta = 2.0 * np.pi * np.arange(a, dtype=np.float64) / a
    bilat = np.abs(np.cos(theta)) > 0.60
    t_sub = target[4:z - 4]
    t_pts_scored = _polar_to_xyz(t_sub, z_start=4)[:, bilat, :].reshape(-1, 3)
    t_rad_scored = t_sub[:, bilat].ravel()

    t_len = r_seq.shape[0]
    out = np.empty((t_len, t_rad_scored.size), dtype=np.float64)
    for t in range(t_len):
        s_sub = r_seq[t, 4:z - 4]
        s_pts = _polar_to_xyz(s_sub, z_start=4).reshape(-1, 3)
        tree = cKDTree(s_pts)
        dists, _ = tree.query(t_pts_scored)
        s_rad_scored = s_sub[:, bilat].ravel()
        # Positive inside (s >= t), negative outside (t > s), zero at contact.
        sign = np.where(s_rad_scored >= t_rad_scored, 1.0, -1.0)
        out[t] = dists * sign
    return out


def _course_mask_gaps(r_seq, mask, jaw_i):
    """Max-per-8-sector unsigned min 3D distance from nominal mask to skin on neck planes."""
    a = mask.shape[1]
    m_neck = _polar_to_xyz(mask[3:jaw_i], z_start=3)  # (Z_neck, A, 3)
    m_blocks = [blk.reshape(-1, 3) for blk in np.split(m_neck, 8, axis=1)]

    t_len = r_seq.shape[0]
    out = np.empty((t_len, 8), dtype=np.float64)
    for t in range(t_len):
        s_neck = _polar_to_xyz(r_seq[t, 3:jaw_i], z_start=3).reshape(-1, 3)
        tree = cKDTree(s_neck)
        for b_idx, blk_pts in enumerate(m_blocks):
            dists, _ = tree.query(blk_pts)
            out[t, b_idx] = float(np.max(dists))
    return out


def _course_area_and_trends(r_seq, plan, jaw_i, fractions):
    """Neck area % change P(t, i) and endpoint trend B(F, i) for all acquired F >= 5."""
    s_plan = _polygon_area_slices(plan[3:jaw_i])
    t_len = r_seq.shape[0]
    n_neck = jaw_i - 3
    p_mat = np.empty((t_len, n_neck), dtype=np.float64)
    for t in range(t_len):
        s_t = _polygon_area_slices(r_seq[t, 3:jaw_i])
        p_mat[t] = 100.0 * (s_t / s_plan - 1.0)

    fx_arr = np.asarray(fractions, dtype=np.float64)
    endpoints = [idx for idx, f in enumerate(fractions) if f >= 5]
    b_list = []
    for ep_idx in endpoints:
        f_end = float(fractions[ep_idx])
        x = np.concatenate(([0.0], fx_arr[:ep_idx + 1]))
        xc = x - np.mean(x)
        # P at fraction 0 is identically 0.
        w = f_end * xc[1:] / float(xc @ xc)
        b_list.append(w @ p_mat[:ep_idx + 1])
    b_mat = np.asarray(b_list, dtype=np.float64)
    return p_mat, b_mat


def score_course(r_pred, course):
    """Compute all 6 CONTRACT.md error metrics for a single course."""
    r = np.asarray(r_pred, dtype=np.float64)
    y = np.asarray(course["y_true"], dtype=np.float64)
    plan = course["plan"]
    target = course["target"]
    mask = course["mask"]
    jaw = course["jaw"]
    fractions = course["fractions"]
    z, a = plan.shape

    # Determine jaw slice index strictly per CONTRACT/helpers.get_min_mandible_slice.
    z_grid = 3.0 * np.arange(z, dtype=np.float64)
    jaw_i = int(np.argmin(np.abs(z_grid - float(np.min(jaw[:, 2])))))

    diff = r - y
    abs_d = np.abs(diff)
    skin_err = 0.5 * (float(np.mean(abs_d)) + tail_mean(abs_d))
    detail_err = float(np.mean(np.abs(diff - np.roll(diff, 1, axis=-1))))

    c_r = _course_clearances(r, target, z, a)
    c_y = _course_clearances(y, target, z, a)
    e_tgt = np.abs(c_r - c_y)
    m_prot = np.maximum(0.0, np.minimum(c_r, 0.0) - np.minimum(c_y, 0.0))
    target_err = 0.50 * float(np.mean(e_tgt)) + 0.35 * tail_mean(e_tgt) + 0.15 * tail_mean(m_prot)

    g_r = _course_mask_gaps(r, mask, jaw_i)
    g_y = _course_mask_gaps(y, mask, jaw_i)
    mask_err = float(np.mean(np.abs(g_r - g_y)))

    p_r, b_r = _course_area_and_trends(r, plan, jaw_i, fractions)
    p_y, b_y = _course_area_and_trends(y, plan, jaw_i, fractions)
    area_err = float(np.mean(np.abs(p_r - p_y)))
    trend_err = float(np.mean(np.abs(b_r - b_y)))

    return {
        "skin": skin_err,
        "detail": detail_err,
        "target": target_err,
        "mask": mask_err,
        "area": area_err,
        "trend": trend_err,
    }


def verify_upstream_equivalence(r_pred, course, starter_helpers, starter_slopes):
    """Cross-check independent metric routines against exact upstream helpers & get_slopes."""
    r = np.asarray(r_pred, dtype=np.float64)
    plan = course["plan"]
    z, a = plan.shape
    jaw_i = int(np.argmin(np.abs(3.0 * np.arange(z, dtype=np.float64) - float(np.min(course["jaw"][:, 2])))))

    case_ref = {
        "plan": plan,
        "target": course["target"],
        "mask": course["mask"],
        "jaw": course["jaw"],
    }
    ptv_up, gaps_up, area_up = [], [], []
    for t in range(r.shape[0]):
        p_t, g_t, a_t = starter_helpers.measure(r[t], case_ref)
        ptv_up.append(p_t.ravel())
        gaps_up.append(g_t)
        area_up.append(a_t)
    ptv_up = np.asarray(ptv_up, dtype=np.float64)
    gaps_up = np.asarray(gaps_up, dtype=np.float64)
    area_up = np.asarray(area_up, dtype=np.float64)
    ref_area = starter_helpers.measure(plan, case_ref)[2]
    delta_up = 100.0 * (area_up / ref_area - 1.0)

    series = {"body": np.zeros_like(ref_area)}
    for fx, val in zip(course["fractions"], delta_up):
        series[f"body-{fx}"] = val
    trends_up = np.asarray(
        [f * starter_slopes.get_patient_slope_for_num_fx(series, f) for f in course["fractions"] if f >= 5],
        dtype=np.float64,
    )

    c_ind = _course_clearances(r, course["target"], z, a)
    g_ind = _course_mask_gaps(r, course["mask"], jaw_i)
    p_ind, b_ind = _course_area_and_trends(r, plan, jaw_i, course["fractions"])

    max_diff = max(
        float(np.max(np.abs(c_ind - ptv_up))),
        float(np.max(np.abs(g_ind - gaps_up))),
        float(np.max(np.abs(p_ind - delta_up))),
        float(np.max(np.abs(b_ind - trends_up))),
    )
    if max_diff > 1e-10:
        raise AssertionError(f"Upstream metric cross-check discrepancy: {max_diff:.3e}")
    return max_diff

import cv2
import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.special import expit
from skimage.measure import find_contours

from .engine import expand_features
from .utils.util import warp_image_with_flow, warp_feature_with_flow


def _pull_np(arr, grid, order=1):
    return ndimage.map_coordinates(arr, grid[::-1], order=order, mode="nearest")


def _warp_scalar(arr, flow):
    t = torch.from_numpy(arr[None, None].astype(np.float32))
    f = torch.from_numpy(flow[None].astype(np.float32))
    return warp_image_with_flow(t, f)[0, 0].numpy()


def _warp_channels(arr, flow):
    t = torch.from_numpy(arr[None].astype(np.float32))
    f = torch.from_numpy(flow[None].astype(np.float32))
    return warp_feature_with_flow(t, f)[0].numpy()


def _closed_trace(score, spacing, stiffness=0.85):
    n_pts, width = score.shape
    shifts = np.arange(-5, 6)
    cols = np.arange(width)
    idx = cols[None, :] + shifts[:, None]
    allowed = (idx >= 0) & (idx < width)
    idx = np.clip(idx, 0, width - 1)
    trans = np.where(allowed, stiffness * (shifts[:, None] * spacing) ** 2, 1e6)
    vals = score[-1].copy()
    choices = np.empty((2 * n_pts, width), dtype=np.int16)
    for i in range(2 * n_pts):
        cand = vals[idx] - trans
        best = cand.argmax(axis=0)
        vals = score[i % n_pts] + cand[best, cols]
        vals -= vals.max()
        choices[i] = idx[best, cols]
    res = np.empty(n_pts, dtype=np.intp)
    j = int(vals.argmax())
    for i in range(2 * n_pts - 1, n_pts - 1, -1):
        res[i - n_pts] = j
        j = int(choices[i, j])
    return res


def _periodic_smooth(vals, weights, n_modes=10, lam=0.35):
    n = len(vals)
    theta = np.arange(n, dtype=np.float64) * (2.0 * np.pi / n)
    ks = np.arange(1, n_modes + 1, dtype=np.float64)
    modes = np.column_stack([
        np.ones(n, dtype=np.float64),
        np.cos(theta[:, None] * ks[None, :]),
        np.sin(theta[:, None] * ks[None, :]),
    ])
    pen = lam * np.r_[0.0, (ks / 4.0) ** 4, (ks / 4.0) ** 4]
    w = weights.astype(np.float64).copy()
    coef = np.zeros(modes.shape[1], dtype=np.float64)
    for _ in range(4):
        mw = modes.T * w
        coef = np.linalg.solve(mw @ modes + np.diag(pen + 1e-5), mw @ vals)
        res = vals - modes @ coef
        w = weights / np.sqrt(1.0 + (res / 0.75) ** 2)
    return modes @ coef


def _extract_closed_contour(logit_map, n_pts=144):
    h, w = logit_map.shape
    smooth = ndimage.gaussian_filter(logit_map.astype(np.float64), 1.0)
    contours = find_contours(smooth, 0.0)
    best = None
    best_len = 0.0
    for c in contours:
        if len(c) < 12:
            continue
        if np.hypot(c[0, 0] - c[-1, 0], c[0, 1] - c[-1, 1]) > 4.0:
            continue
        seg = np.diff(c, axis=0)
        perim = float(np.sum(np.hypot(seg[:, 0], seg[:, 1])))
        if perim > best_len:
            best_len = perim
            best = c
    if best is None:
        cy, cx = np.unravel_index(np.argmax(smooth), smooth.shape)
        th = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
        pts_xy = np.column_stack([cx + 16.0 * np.cos(th), cy + 14.0 * np.sin(th)])
    else:
        xy = best[:, ::-1]
        if np.hypot(*(xy[0] - xy[-1])) > 1e-3:
            xy = np.vstack([xy, xy[0]])
        d = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
        s = np.concatenate([[0.0], np.cumsum(d)])
        total = max(float(s[-1]), 1e-6)
        s_u = np.linspace(0.0, total, n_pts, endpoint=False)
        pts_xy = np.column_stack([
            np.interp(s_u, s, xy[:, 0]),
            np.interp(s_u, s, xy[:, 1]),
        ])

    px = _periodic_smooth(pts_xy[:, 0], np.ones(n_pts), n_modes=12, lam=0.05)
    py = _periodic_smooth(pts_xy[:, 1], np.ones(n_pts), n_modes=12, lam=0.05)
    pts_xy = np.column_stack([px, py])

    tx = np.roll(px, -1) - np.roll(px, 1)
    ty = np.roll(py, -1) - np.roll(py, 1)
    tnorm = np.maximum(np.hypot(tx, ty), 1e-6)
    tx /= tnorm
    ty /= tnorm
    nx, ny = ty, -tx
    probe_out = _pull_np(smooth, np.stack([px + 1.5 * nx, py + 1.5 * ny]), order=1)
    probe_in = _pull_np(smooth, np.stack([px - 1.5 * nx, py - 1.5 * ny]), order=1)
    if float(np.mean(probe_out - probe_in)) > 0.0:
        nx, ny = -nx, -ny
    return pts_xy, np.column_stack([nx, ny])


def _contour_to_sdf(pts_xy, shape):
    h, w = shape
    n = len(pts_xy)
    p_next = np.roll(pts_xy, -1, axis=0)
    dense = np.empty((3 * n, 2), dtype=np.float64)
    dense[0::3] = pts_xy
    dense[1::3] = (2.0 * pts_xy + p_next) / 3.0
    dense[2::3] = (pts_xy + 2.0 * p_next) / 3.0

    y, x = np.indices((h, w), dtype=np.float64)
    tree = cKDTree(dense)
    dist, _ = tree.query(np.column_stack([x.ravel(), y.ravel()]))
    dist = dist.reshape(h, w)

    scale = 4
    poly = np.round(dense * scale).astype(np.int32)
    hi_mask = np.zeros((h * scale, w * scale), dtype=np.uint8)
    cv2.fillPoly(hi_mask, [poly], 1)
    inside = hi_mask[0::scale, 0::scale] > 0
    return np.where(inside, dist, -dist).astype(np.float32)


def _localize_capsule_sdf(echo_map, img_clean, rel_map, init_logit, prior_strength=0.022, search_half=9.0, dp_stiff=0.95):
    """Normal-band capsule contour localization supporting concave/bilobar boundaries and double-echo rejection."""
    h, w = echo_map.shape
    pts_xy, norm_xy = _extract_closed_contour(init_logit, n_pts=144)
    n_pts = len(pts_xy)

    step = 0.25
    offsets = np.arange(-search_half, search_half + step, step)
    rx = pts_xy[:, 0:1] + norm_xy[:, 0:1] * offsets[None, :]
    ry = pts_xy[:, 1:2] + norm_xy[:, 1:2] * offsets[None, :]
    ray_pts = np.stack([rx, ry], axis=0)

    e_prof = _pull_np(echo_map.astype(np.float64), ray_pts, order=3)
    i_prof = _pull_np(img_clean.astype(np.float64), ray_pts, order=3)
    r_prof = _pull_np(rel_map.astype(np.float64), ray_pts, order=1)

    e_arc = ndimage.gaussian_filter1d(e_prof, 1.3, axis=0, mode="wrap")
    i_arc = ndimage.gaussian_filter1d(i_prof, 1.3, axis=0, mode="wrap")
    narrow = ndimage.gaussian_filter1d(e_arc, 0.48 / step, axis=1)
    broad = ndimage.gaussian_filter1d(e_arc, 1.65 / step, axis=1)
    dog = narrow - broad

    def shifted(arr, dist):
        idx = np.clip(np.arange(len(offsets)) + round(dist / step), 0, len(offsets) - 1)
        return arr[:, idx]

    # Parenchyma contrast: dark interior (s < 0) to brighter periprostatic fat (s > 0)
    i_smooth = ndimage.gaussian_filter1d(i_arc, 0.65 / step, axis=1)
    inside = sum(shifted(i_smooth, d) for d in (-4.5, -3.5, -2.5, -1.5)) / 4.0
    outside = sum(shifted(i_smooth, d) for d in (1.5, 2.5, 3.5, 4.5)) / 4.0

    mag_dog = max(float(np.quantile(np.abs(dog), 0.88)), 0.015)
    mag_i = max(float(np.quantile(np.abs(outside - inside), 0.85)), 0.015)
    ridge = dog / mag_dog
    trans = np.clip((outside - inside) / (2.2 * mag_i), -1.6, 1.6)

    # Strong double-echo rejection: exterior ghost has NO dark-to-bright transition
    # and is preceded 2.75..6.5 px inward by an inner capsule peak + positive transition.
    earlier = np.maximum.reduce([
        shifted(ridge + 0.85 * trans, d) for d in (-6.5, -5.5, -4.5, -3.5, -2.75)
    ])
    ray_rel = np.clip(r_prof, 0.05, 1.0)

    # Global sector-pooled inner-capsule hypothesis check (using median across sectors
    # so a lateral translation of init_logit never triggers a false uniform shrinkage!)
    sec_w = ray_rel.reshape(12, -1, len(offsets)).mean(axis=1)
    sec_r = (ridge * ray_rel).reshape(12, -1, len(offsets)).sum(axis=1) / np.maximum(sec_w * (n_pts // 12), 1e-4)
    sec_t = (trans * ray_rel).reshape(12, -1, len(offsets)).sum(axis=1) / np.maximum(sec_w * (n_pts // 12), 1e-4)
    g_ridge = np.median(np.clip(sec_r, -1.5, 2.2), axis=0)
    g_trans = np.median(np.clip(sec_t, -1.5, 1.5), axis=0)
    g_score = g_ridge + 1.15 * g_trans - 0.010 * (offsets ** 2) - 0.020 * offsets
    g_best = int(np.argmax(g_score))
    g_shift = float(offsets[g_best])
    inner_mask = (offsets <= g_shift - 2.5) & (offsets >= g_shift - 6.0) & (g_ridge > 0.12) & (g_trans > 0.25)
    if np.any(inner_mask):
        i_cand = int(np.argmax(np.where(inner_mask, g_score, -1e9)))
        if g_trans[i_cand] > g_trans[g_best] + 0.20 and g_score[i_cand] > g_score[g_best] - 0.50:
            g_shift = float(offsets[i_cand])
    # Only apply global prior shift when median sector evidence is genuinely strong
    if g_trans[int(np.argmin(np.abs(offsets - g_shift)))] > 0.20:
        prior_center = float(np.clip(g_shift if abs(g_shift) > 1.2 else 0.5 * g_shift, -5.0, 4.0))
    else:
        prior_center = 0.0

    data_score = (
        np.clip(ridge, -2.0, 3.0)
        + 0.92 * trans
        - 0.85 * np.maximum(earlier - 0.45, 0.0)
    )
    score = ray_rel * data_score - prior_strength * ((offsets[None, :] - prior_center) ** 2) - 0.025 * (offsets[None, :] - prior_center)

    line = _closed_trace(score, step, stiffness=dp_stiff)
    rows = np.arange(n_pts)
    l_v = ridge[rows, np.maximum(line - 1, 0)]
    m_v = ridge[rows, line]
    r_v = ridge[rows, np.minimum(line + 1, len(offsets) - 1)]
    curv = np.maximum(2.0 * m_v - l_v - r_v, 0.0)
    sub = np.clip(0.5 * (r_v - l_v) / np.maximum(curv, 1e-3), -1.0, 1.0)
    raw_shift = offsets[line] + step * sub

    ray_conf = np.clip(r_prof[rows, line], 0.05, 1.0) * np.clip((m_v + 0.4 * trans[rows, line] - 0.05) / 1.0, 0.05, 1.0)
    smooth_shift = _periodic_smooth(raw_shift, 0.08 + ray_conf, n_modes=11, lam=0.22) - 0.08

    new_pts = pts_xy + norm_xy * smooth_shift[:, None]
    new_pts[:, 0] = np.clip(_periodic_smooth(new_pts[:, 0], np.ones(n_pts), n_modes=12, lam=0.04), 2.0, w - 3.0)
    new_pts[:, 1] = np.clip(_periodic_smooth(new_pts[:, 1], np.ones(n_pts), n_modes=12, lam=0.04), 2.0, h - 3.0)

    sdf = _contour_to_sdf(new_pts, (h, w))
    y, x = np.indices((h, w), dtype=np.float64)
    tree = cKDTree(new_pts)
    _, nn_idx = tree.query(np.column_stack([x.ravel(), y.ravel()]))
    conf_2d = (ray_conf[nn_idx].reshape(h, w) * rel_map).astype(np.float32)
    return sdf, conf_2d, float(np.median(ray_conf))


def repair(images, teacher, restored, features, flow):
    """Strictly causal coupled 3D-anatomy and 24-channel gated drift repair."""
    n, h, w = images.shape
    if min(h, w) < 14:
        return expit(0.5 * (teacher + restored)).astype(np.float32)

    Phi_all = expand_features(
        torch.from_numpy(images.astype(np.float32)),
        torch.from_numpy(features.astype(np.float32)),
    ).numpy()
    C = Phi_all.shape[1]

    clutter_sum = np.zeros((h, w), dtype=np.float64)
    clutter_sq = np.zeros((h, w), dtype=np.float64)
    clutter_wt = np.zeros((h, w), dtype=np.float64)

    H_temp = np.zeros((C, C), dtype=np.float64)
    b_temp = np.zeros(C, dtype=np.float64)
    H_cap = np.zeros((C, C), dtype=np.float64)
    b_cap = np.zeros(C, dtype=np.float64)

    w_cur = np.zeros(C, dtype=np.float64)
    e_bar_prev = None
    rel_bar_prev = None
    z_hat_prev = None
    z_cap_prev = None
    raw_hp_prev = None

    soft_out = np.empty((n, h, w), dtype=np.float32)

    for t in range(n):
        img_t = images[t].astype(np.float32)
        raw_hp_t = (img_t - ndimage.gaussian_filter(img_t, 3.2)).astype(np.float64)
        if t >= 1:
            fl = flow[t - 1]
            speed = np.hypot(fl[0], fl[1])
            wt_m = np.clip((speed - 0.75) / 1.3, 0.0, 1.0).astype(np.float64)
            if t == 1:
                clutter_sum += wt_m * raw_hp_prev
                clutter_sq += wt_m * (raw_hp_prev ** 2)
                clutter_wt += wt_m
            clutter_sum += wt_m * raw_hp_t
            clutter_sq += wt_m * (raw_hp_t ** 2)
            clutter_wt += wt_m
        if t >= 3:
            mean_c = clutter_sum / np.maximum(clutter_wt, 1e-6)
            var_c = np.maximum(clutter_sq / np.maximum(clutter_wt, 1e-6) - mean_c ** 2, 1e-6)
            snr = (mean_c ** 2) / (var_c + 2.5e-4)
            eff = np.maximum(clutter_wt - 1.5, 0.0)
            shrink = (eff / (eff + 1.5)) * (snr / (snr + 0.35))
            ring_t = (shrink * mean_c).astype(np.float32)
        else:
            ring_t = np.zeros((h, w), dtype=np.float32)

        img_clean = np.clip(img_t - ring_t, 0.0, 1.0)
        low5 = ndimage.gaussian_filter(img_clean, 4.5)
        e_t = np.clip((img_clean - low5) / (low5 + 0.08), -0.8, 1.2).astype(np.float32)
        rel_t = np.clip((low5 - 0.05) / 0.16, 0.05, 1.0).astype(np.float32)

        if t >= 1 and e_bar_prev is not None:
            e_warp = _warp_scalar(e_bar_prev, flow[t - 1])
            r_warp = _warp_scalar(rel_bar_prev, flow[t - 1])
            w_cur_e = rel_t
            w_prev_e = 0.55 * r_warp
            e_bar = ((w_cur_e * e_t + w_prev_e * e_warp) / np.maximum(w_cur_e + w_prev_e, 1e-5)).astype(np.float32)
            rel_bar = np.maximum(rel_t, 0.70 * r_warp).astype(np.float32)
        else:
            e_bar = e_t
            rel_bar = rel_t

        m_t = (0.55 * teacher[t] + 0.45 * restored[t]).astype(np.float64)
        Phi_t = Phi_all[t].astype(np.float64)
        X_t = Phi_t.reshape(C, -1)

        if t == 0:
            L_init = m_t.copy()
            w_prov = w_cur.copy()
            dm_t = None
            dX_t = None
        else:
            m_prev_w = _warp_scalar(
                (0.55 * teacher[t - 1] + 0.45 * restored[t - 1]).astype(np.float32),
                flow[t - 1],
            ).astype(np.float64)
            Phi_prev_w = _warp_channels(Phi_all[t - 1], flow[t - 1]).astype(np.float64)
            dm_t = (m_t - m_prev_w).ravel()
            dX_t = (Phi_t - Phi_prev_w).reshape(C, -1)
            z_pred = _warp_scalar(z_hat_prev, flow[t - 1]).astype(np.float64)
            band_t = (np.abs(z_pred) < 16.0).ravel().astype(np.float64)
            w_tmp = w_cur.copy()
            # Graduated wide-to-tight IRLS so abrupt feature-explained regime shifts
            # are immediately fitted rather than rejected as outliers!
            for s_irls in (4.5, 1.8, 0.85):
                res_d = dm_t + w_tmp @ dX_t
                wt_d = band_t / (1.0 + (res_d / s_irls) ** 2)
                Ht_p = H_temp + (dX_t * wt_d) @ dX_t.T
                bt_p = b_temp - (dX_t * wt_d) @ dm_t
                H_tot = Ht_p + 0.38 * H_cap + 10.0 * np.eye(C)
                b_tot = bt_p + 0.38 * b_cap
                w_tmp = np.linalg.solve(H_tot, b_tot)
            w_prov = w_tmp
            L_drift_prov = m_t + (w_prov @ X_t).reshape(h, w)
            alpha_p = 0.80 if t >= 2 else 0.65
            L_init = alpha_p * L_drift_prov + (1.0 - alpha_p) * z_pred

        prior_s = 0.006 if t == 0 else (0.012 if t == 1 else (0.018 if t == 2 else 0.026))
        s_half = 11.5 if t <= 1 else 9.0
        stiff = 0.50 if t == 0 else (0.75 if t == 1 else 0.95)
        z_cap_t, conf_cap, med_q = _localize_capsule_sdf(
            e_bar, img_clean, rel_bar, L_init, prior_strength=prior_s, search_half=s_half, dp_stiff=stiff
        )
        # Second tight pass on early frames (t <= 2) snaps immediately onto true capsule
        if t <= 2:
            z_cap_t, conf_cap, med_q = _localize_capsule_sdf(
                e_bar, img_clean, rel_bar, z_cap_t, prior_strength=0.032, search_half=5.5, dp_stiff=0.95
            )

        # Rapidly forget noisy early cold-start anchors once multi-frame drift converges
        if t >= 1:
            decay_c = 0.15 if t == 1 else (0.55 if t == 2 else (0.78 if t == 3 else 0.88))
            H_cap *= decay_c
            b_cap *= decay_c

        band_c = (np.abs(z_cap_t) <= 5.5).ravel().astype(np.float64)
        wc_base = band_c * (conf_cap.ravel().astype(np.float64) ** 2) * np.exp(-0.5 * (z_cap_t.ravel() / 3.5) ** 2)
        target_cap = (z_cap_t.astype(np.float64) - m_t).ravel()
        res_cap = target_cap - w_prov @ X_t
        wt_cap = wc_base / (1.0 + (res_cap / 1.0) ** 2)
        # Weight t=0 capsule anchor lightly since transient drift isn't separated yet
        cap_scale = 0.25 if t == 0 else 1.0
        H_cap += cap_scale * (X_t * wt_cap) @ X_t.T
        b_cap += cap_scale * (X_t * wt_cap) @ target_cap

        if t >= 1:
            z_cap_prev_w = _warp_scalar(z_cap_prev, flow[t - 1]).astype(np.float64)
            if t == 1:
                # Do not treat cold-start t=0 contour correction as anatomical evolution
                dz_anat = np.zeros((h, w), dtype=np.float64)
            else:
                dz_anat = ndimage.gaussian_filter(z_cap_t.astype(np.float64) - z_cap_prev_w, 2.5)
                dz_anat = np.clip(dz_anat, -0.75, 0.75)
            dm_clean = dm_t - dz_anat.ravel()
            z_pred = _warp_scalar(z_hat_prev, flow[t - 1]).astype(np.float64)
            band_t = (np.abs(z_pred) < 16.0).ravel().astype(np.float64)
            res_d = dm_clean + w_prov @ dX_t
            wt_d = band_t / (1.0 + (res_d / 0.75) ** 2)
            H_temp += (dX_t * wt_d) @ dX_t.T
            b_temp -= (dX_t * wt_d) @ dm_clean

        lam_cap = 0.70 if t == 0 else 0.42
        lam_reg = 24.0 if t == 0 else 7.5
        w_cur = np.linalg.solve(H_temp + lam_cap * H_cap + lam_reg * np.eye(C), b_temp + lam_cap * b_cap)

        L_corr = (m_t + (w_cur @ X_t).reshape(h, w)).astype(np.float64)

        if t == 0:
            w_sdf = np.clip(0.28 + 0.58 * conf_cap, 0.22, 0.86)
            z_hat = w_sdf * z_cap_t + (1.0 - w_sdf) * L_corr
        else:
            z_prop = _warp_scalar(z_hat_prev, flow[t - 1]).astype(np.float64) + dz_anat
            near_b = np.exp(-0.5 * (z_cap_t / 4.5) ** 2)
            w_c = 0.28 * near_b * np.clip(conf_cap, 0.1, 1.0)
            w_p = 0.28 * (1.0 - w_c)
            w_l = 1.0 - w_c - w_p
            z_hat = w_l * L_corr + w_p * z_prop + w_c * z_cap_t

        z_hat = z_hat.astype(np.float32)
        soft_out[t] = expit(z_hat).astype(np.float32)

        e_bar_prev = e_bar
        rel_bar_prev = rel_bar
        z_hat_prev = z_hat
        z_cap_prev = z_cap_t
        raw_hp_prev = raw_hp_t

    return np.ascontiguousarray(soft_out, dtype=np.float32)

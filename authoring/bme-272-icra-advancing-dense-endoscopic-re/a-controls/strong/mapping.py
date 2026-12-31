"""Control 4 (strong-competent-baseline): robust multi-view depth + glint-rejected RGB fusion
using global gain/black and per-frame constant disparity offset c0 (no field curvature).
"""
import numpy as np
from scipy.ndimage import map_coordinates, median_filter, distance_transform_edt, gaussian_filter


def update(cloud, normals, scale2, K, poses, state):
    N, H, W, _ = cloud.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float64),
                         np.arange(H, dtype=np.float64), indexing="xy")

    gains = state["gains"]
    blacks = state["blacks"]
    disp_c0 = state["disp_c0"]

    # Initialize anchor depth from frame 0 with hole filling
    z0 = cloud[0, :, :, 2].astype(np.float64)
    v0 = (z0 >= 15.0) & (z0 <= 70.0)
    if np.any(v0) and not np.all(v0):
        _, idx = distance_transform_edt(~v0, return_indices=True)
        z_cur = z0[idx[0], idx[1]]
    else:
        z_cur = np.where(v0, z0, 38.0)
    z_cur = gaussian_filter(median_filter(z_cur, size=3), sigma=0.7)

    # Pre-clean per-frame depths with global constant disparity offset c0[t]
    z_cals = []
    v_masks = []
    rgb_cals = []
    for t in range(N):
        zt = cloud[t, :, :, 2].astype(np.float64)
        vt = (zt >= 15.0) & (zt <= 70.0)
        if np.any(vt):
            zf = zt.copy()
            if not np.all(vt):
                _, idx = distance_transform_edt(~vt, return_indices=True)
                zf = zf[idx[0], idx[1]]
            med = median_filter(zf, size=3)
            vt = vt & (np.abs(zt - med) < 1.2)
        d_cal = np.where(vt, np.clip(1.0 / np.maximum(zt, 10.0) - disp_c0[t], 1.0 / 90.0, 1.0 / 12.0), 0.0)
        z_cals.append(np.where(vt, 1.0 / np.maximum(d_cal, 1e-6), 0.0))
        v_masks.append(vt)
        rgb_t = (cloud[t, :, :, 3:6].astype(np.float64) - blacks[t]) / max(gains[t], 0.4)
        rgb_cals.append(rgb_t)

    # 2 passes of multi-view robust depth & glint-rejected diffuse RGB fusion
    for _ in range(2):
        P0 = np.stack([(xs - cx) / fx * z_cur, (ys - cy) / fy * z_cur, z_cur], axis=-1)
        z_stack = np.full((N, H, W), np.nan, dtype=np.float64)
        c_stack = np.full((N, H, W, 3), np.nan, dtype=np.float64)
        for t in range(N):
            R, tv = poses[t, :3, :3], poses[t, :3, 3]
            Pc = P0 @ R.T + tv
            u = fx * Pc[..., 0] / Pc[..., 2] + cx
            v = fy * Pc[..., 1] / Pc[..., 2] + cy
            inb = (u >= 0.0) & (u <= W - 1.0) & (v >= 0.0) & (v <= H - 1.0) & (Pc[..., 2] > 10.0)

            z_num = map_coordinates(z_cals[t], [v, u], order=1, mode="nearest")
            z_den = map_coordinates(v_masks[t].astype(np.float64), [v, u], order=1, mode="nearest")
            ok = inb & (z_den > 0.70)
            zs = np.where(ok, z_num / np.maximum(z_den, 1e-6), 38.0)
            rc = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
            Pw = (zs[..., None] * rc - tv) @ R
            z_stack[t] = np.where(ok, Pw[..., 2], np.nan)

            for ch in range(3):
                c_stack[t, ..., ch] = np.where(
                    inb, map_coordinates(rgb_cals[t][..., ch], [v, u], order=1, mode="nearest"), np.nan
                )

        z_med = np.nanmedian(z_stack, axis=0)
        z_med = np.where(np.isfinite(z_med), z_med, z_cur)
        res = np.abs(z_stack - z_med[None])
        w = np.where(np.isfinite(res) & (res < 0.75), 1.0 / np.maximum(res, 0.12), 0.0)
        w_sum = np.sum(w, axis=0)
        z_fuse = np.where(w_sum > 0, np.nansum(w * z_stack, axis=0) / np.maximum(w_sum, 1e-12), z_med)
        z_cur = 0.65 * z_fuse + 0.35 * gaussian_filter(z_fuse, sigma=0.7)

    # Glint-rejected RGB fusion (reject positive specular spikes above 25th percentile)
    c_base = np.nanpercentile(c_stack, 25, axis=0)
    glint_ok = np.max(c_stack - c_base[None], axis=-1) < 0.035
    w_c = glint_ok[..., None] & np.isfinite(c_stack)
    rgb_fuse = np.where(w_c.sum(axis=0) > 0,
                        np.nansum(np.where(w_c, c_stack, 0.0), axis=0) / np.maximum(w_c.sum(axis=0), 1),
                        c_base)
    rgb_out = np.clip(np.where(np.isfinite(rgb_fuse), rgb_fuse, cloud[0, :, :, 3:6]), 0.0, 1.0)
    z_out = np.clip(z_cur, 18.0, 65.0)
    return poses.astype(np.float64), z_out, rgb_out

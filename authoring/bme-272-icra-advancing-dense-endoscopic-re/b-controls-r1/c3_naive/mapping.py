"""Control 3 (decoupled/naive): naive median multi-view fusion without calibration/glint handling."""
import numpy as np
from scipy.ndimage import map_coordinates, distance_transform_edt, gaussian_filter


def update(cloud, normals, scale2, K, poses, state):
    N, H, W, _ = cloud.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float64),
                         np.arange(H, dtype=np.float64), indexing="xy")

    # Seed depth from frame 0 hole-filled
    z0 = cloud[0, :, :, 2].astype(np.float64).copy()
    valid0 = (z0 >= 18.0) & (z0 <= 65.0)
    if np.any(valid0) and not np.all(valid0):
        _, idx = distance_transform_edt(~valid0, return_indices=True)
        z_cur = z0[idx[0], idx[1]]
    else:
        z_cur = np.where(valid0, z0, 38.0)
    z_cur = gaussian_filter(z_cur, sigma=1.0)

    # Multi-view median depth & RGB fusion (ignoring disparity calibration & radiometric drift)
    for _ in range(2):
        P0 = np.stack([(xs - cx) / fx * z_cur, (ys - cy) / fy * z_cur, z_cur], axis=-1)
        z_stack = np.full((N, H, W), np.nan, dtype=np.float64)
        c_stack = np.full((N, H, W, 3), np.nan, dtype=np.float64)
        for t in range(N):
            R, tv = poses[t, :3, :3], poses[t, :3, 3]
            Pc = P0 @ R.T + tv
            u = fx * Pc[..., 0] / Pc[..., 2] + cx
            v = fy * Pc[..., 1] / Pc[..., 2] + cy
            inb = (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1) & (Pc[..., 2] > 10.0)
            zt = cloud[t, :, :, 2].astype(np.float64)
            vt = (zt > 15.0) & (zt < 70.0)
            z_num = map_coordinates(np.where(vt, zt, 0.0), [v, u], order=1, mode="nearest")
            z_den = map_coordinates(vt.astype(np.float64), [v, u], order=1, mode="nearest")
            ok = inb & (z_den > 0.7)
            zs = np.where(ok, z_num / np.maximum(z_den, 1e-6), 38.0)
            rc = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
            Pw = (zs[..., None] * rc - tv) @ R
            z_stack[t] = np.where(ok, Pw[..., 2], np.nan)
            ct = cloud[t, :, :, 3:6].astype(np.float64)
            for ch in range(3):
                c_stack[t, ..., ch] = np.where(inb, map_coordinates(ct[..., ch], [v, u], order=1, mode="nearest"), np.nan)
        z_med = np.nanmedian(z_stack, axis=0)
        z_cur = np.where(np.isfinite(z_med), z_med, z_cur)

    z_out = np.clip(0.6 * z_cur + 0.4 * gaussian_filter(z_cur, sigma=0.7), 18.0, 65.0)
    rgb_med = np.nanmedian(c_stack, axis=0)
    rgb_out = np.clip(np.where(np.isfinite(rgb_med), rgb_med, cloud[0, :, :, 3:6]), 0.0, 1.0)
    return poses.astype(np.float64), z_out, rgb_out

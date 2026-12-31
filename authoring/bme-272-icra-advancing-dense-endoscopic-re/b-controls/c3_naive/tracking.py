"""Control 3 (decoupled/naive): depth-only point-to-plane ICP ignoring RGB & disparity calibration."""
import numpy as np
from scipy.ndimage import map_coordinates


def _skew(v):
    return np.array([[0.0, -v[2], v[1]],
                     [v[2], 0.0, -v[0]],
                     [-v[1], v[0], 0.0]], dtype=np.float64)


def _exp_so3(w):
    th = np.linalg.norm(w)
    if th < 1e-10:
        return np.eye(3) + _skew(w)
    K = _skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def _project_se3(T):
    out = np.eye(4, dtype=np.float64)
    U, _, Vt = np.linalg.svd(T[:3, :3])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    out[:3, :3] = R
    out[:3, 3] = np.clip(T[:3, 3], -9.99, 9.99)
    return out


def track(cloud, normals, scale2, K, prior):
    # Depth-only projective point-to-plane ICP against frame 0 (no RGB, no disparity calibration)
    N, H, W, _ = cloud.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    p0 = cloud[0, :, :, :3].astype(np.float64)
    n0 = normals[0].astype(np.float64)
    v0 = (p0[..., 2] > 15.0) & (p0[..., 2] < 70.0) & (np.linalg.norm(n0, axis=-1) > 0.5)
    pts0 = p0[v0]
    nrm0 = n0[v0]

    poses = np.zeros((N, 4, 4), dtype=np.float64)
    poses[0] = np.eye(4, dtype=np.float64)
    for t in range(1, N):
        T = _project_se3(prior[t])
        pt = cloud[t, :, :, :3].astype(np.float64)
        vt = (pt[..., 2] > 15.0) & (pt[..., 2] < 70.0)
        for _ in range(8):
            R, tv = T[:3, :3], T[:3, 3]
            pc = pts0 @ R.T + tv
            u = fx * pc[:, 0] / pc[:, 2] + cx
            v = fy * pc[:, 1] / pc[:, 2] + cy
            inb = (u >= 1) & (u <= W - 2) & (v >= 1) & (v <= H - 2) & (pc[:, 2] > 10.0)
            ui, vi = np.round(u[inb]).astype(int), np.round(v[inb]).astype(int)
            ok = vt[vi, ui]
            if ok.sum() < 50:
                break
            src = pc[inb][ok]
            tgt = pt[vi[ok], ui[ok]]
            n_c = (nrm0[inb][ok]) @ R.T
            r = np.sum((src - tgt) * n_c, axis=1)
            # Huber weight
            w = 1.0 / np.maximum(np.abs(r), 0.35)
            # Jacobian of (exp(dw) R p + t + dt - tgt) . n_c wrt [dw, dt]
            J = np.hstack([np.cross(src, n_c), n_c])
            H_mat = (J.T * w) @ J + 1e-3 * np.eye(6)
            g_vec = -(J.T * w) @ r
            dx = np.linalg.solve(H_mat, g_vec)
            dR = _exp_so3(dx[:3])
            T[:3, :3] = dR @ R
            T[:3, 3] = dR @ tv + dx[3:]
            T = _project_se3(T)
        poses[t] = T
    return poses, None

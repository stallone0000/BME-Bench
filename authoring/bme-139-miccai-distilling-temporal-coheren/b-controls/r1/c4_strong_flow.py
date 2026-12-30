"""Control 4 (Strong Competent Baseline): Causal log-texture quadratic polynomial IRLS flow."""
import cv2
import numpy as np


def _norm_tex(img):
    log = np.log(np.clip(img, 0.0, 2.0) + 0.04).astype(np.float32)
    hp = log - cv2.GaussianBlur(log, (0, 0), 3.0)
    pw = cv2.GaussianBlur(hp * hp, (0, 0), 4.0)
    fl = max(float(np.median(pw)) * 0.15, 1e-6)
    return np.clip(hp / np.sqrt(pw + fl), -2.5, 2.5).astype(np.float32)


def _diffeo(flow):
    u, v = flow[0], flow[1]
    uy, ux = np.gradient(u)
    vy, vx = np.gradient(v)
    det = (1.0 - ux) * (1.0 - vy) - uy * vx
    if det.min() >= 0.58 and det.max() <= 1.50:
        return flow.astype(np.float32)
    m = flow.mean(axis=(1, 2), keepdims=True)
    d = flow - m
    lo, hi = 0.0, 1.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        du, dv = d * mid
        uy, ux = np.gradient(du)
        vy, vx = np.gradient(dv)
        dt = (1.0 - ux) * (1.0 - vy) - uy * vx
        if dt.min() >= 0.58 and dt.max() <= 1.50:
            lo = mid
        else:
            hi = mid
    return np.clip(m + d * lo, -24.0, 24.0).astype(np.float32)


def register(images):
    n, h, w = images.shape
    y, x = np.indices((h, w), dtype=np.float32)
    xn = (x - 0.5 * (w - 1)) / (0.5 * w)
    yn = (y - 0.5 * (h - 1)) / (0.5 * h)
    # 6-term quadratic polynomial basis per axis (12 DOF total: trans, rot, scale, shear, flexure)
    B = np.stack([
        np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn
    ], axis=-1).reshape(-1, 6).astype(np.float64)
    M = 6

    out = np.empty((n - 1, 2, h, w), dtype=np.float32)
    tex_prev = _norm_tex(images[0])
    for k in range(n - 1):
        tex_curr = _norm_tex(images[k + 1])
        # Farneback init on normalized texture
        a_u8 = np.clip(127.0 + 48.0 * tex_prev, 0, 255).astype(np.uint8)
        b_u8 = np.clip(127.0 + 48.0 * tex_curr, 0, 255).astype(np.uint8)
        fb = cv2.calcOpticalFlowFarneback(b_u8, a_u8, None, 0.5, 3, 21, 3, 5, 1.2, 0)
        u0 = (-fb[:, :, 0]).ravel().astype(np.float64)
        v0 = (-fb[:, :, 1]).ravel().astype(np.float64)
        G = B.T @ B + 1e-3 * np.eye(M)
        cu = np.linalg.solve(G, B.T @ u0)
        cv_c = np.linalg.solve(G, B.T @ v0)

        gy_a, gx_a = np.gradient(tex_prev)
        pack_a = np.ascontiguousarray(np.stack([tex_prev, gx_a, gy_a], axis=-1), dtype=np.float32)
        for _ in range(8):
            u_g = (B @ cu).reshape(h, w).astype(np.float32)
            v_g = (B @ cv_c).reshape(h, w).astype(np.float32)
            px = x - u_g
            py = y - v_g
            sa = cv2.remap(pack_a, px, py, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            res = (tex_curr - sa[:, :, 0]).ravel().astype(np.float64)
            gx = sa[:, :, 1].ravel().astype(np.float64)
            gy = sa[:, :, 2].ravel().astype(np.float64)
            valid = ((px >= 2) & (px <= w - 3) & (py >= 2) & (py <= h - 3)).ravel().astype(np.float64)
            mad = max(float(np.median(np.abs(res[valid > 0.5]))) * 1.5, 0.15)
            wt = valid / (1.0 + (res / (2.0 * mad)) ** 2)
            Hxx = (B.T * (wt * gx * gx)) @ B + 1e-2 * np.eye(M)
            Hyy = (B.T * (wt * gy * gy)) @ B + 1e-2 * np.eye(M)
            Hxy = (B.T * (wt * gx * gy)) @ B
            Hmat = np.block([[Hxx, Hxy], [Hxy.T, Hyy]])
            rhs = -np.concatenate([B.T @ (wt * gx * res), B.T @ (wt * gy * res)])
            step = np.linalg.solve(Hmat, rhs)
            cu += 0.85 * step[:M]
            cv_c += 0.85 * step[M:]
            if float(np.max(np.abs(step))) < 1e-3:
                break

        fl = np.stack([(B @ cu).reshape(h, w), (B @ cv_c).reshape(h, w)], axis=0).astype(np.float32)
        out[k] = _diffeo(fl)
        tex_prev = tex_curr
    return out

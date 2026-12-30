#!/usr/bin/env bash
# Control 4: strong-competent-baseline
# Competent bug-free 2-stage pipeline:
#   1) Robust Tukey/Huber witness IRLS onto lamp modes for gain
#   2) Stage 1: spectral-median impulse + oversaturation masking + per-band Tikhonov 1D horizontal deconvolution of exact wavelength-dependent PSF
#   3) Stage 2: pixel-wise robust weighted nonlinear Beer-Lambert Gauss-Newton + light spatial Gaussian smoothing + exact constraint projection
cat > /workspace/b_helper.py <<'EOF'
import numpy as np
from scipy.ndimage import gaussian_filter


def estimate_gain_robust(witness, modes, ref):
    S, W, K = witness.shape
    log_w = np.log(np.maximum(witness, 1e-12))
    Q, _ = np.linalg.qr(modes)
    Q3 = np.tile(Q, (S, 1))
    y_all = log_w.transpose(1, 0, 2).reshape(W, S * K)

    med = np.median(log_w, axis=0)
    c = med @ Q
    pred = c @ Q3.T
    for it in range(12):
        r = y_all - pred
        scale = max(float(ref), 1e-4)
        u = np.abs(r) / (2.5 * scale if it < 4 else 4.685 * scale)
        w = (
            np.where(u <= 1.0, 1.0, 1.0 / np.maximum(u, 1e-12))
            if it < 4
            else np.where(u < 1.0, (1.0 - u ** 2) ** 2, 0.0)
        )
        A = np.einsum("wi,ia,ib->wab", w, Q3, Q3) + 1e-10 * np.eye(5)[None]
        b = np.einsum("wi,ia->wa", w * y_all, Q3)
        c = np.linalg.solve(A, b[..., None])[..., 0]
        pred = c @ Q3.T
    return np.clip(np.exp(c @ Q.T), 0.4, 2.5)


def project_P(P):
    P = np.clip(P, 0.0, 1.0)
    ht = P[..., 2] + P[..., 3]
    low = ht < 0.1
    if np.any(low):
        add = 0.5 * (0.1 - ht[low])
        P[low, 2] += add
        P[low, 3] += add
        P = np.clip(P, 0.0, 1.0)
    high = (P[..., 2] + P[..., 3]) > 1.0
    if np.any(high):
        sub = 0.5 * (P[high, 2] + P[high, 3] - 1.0)
        P[high, 2] -= sub
        P[high, 3] -= sub
        P = np.clip(P, 0.0, 1.0)
    return P


def recover_strong_2stage(path, mixed, gain):
    raw = path.raw.astype(np.float64)
    white = path.calibration.white_image.astype(np.float64)
    dark = path.calibration.dark_image.astype(np.float64)
    basis = path.optics["basis"]
    psf = path.optics["psf"]
    sd = path.optics["sd"]
    H, W, K = raw.shape

    scale_wg = white * gain[None]
    m_arr = (raw - dark) / np.maximum(scale_wg, 1e-6)

    med_spec = np.empty_like(m_arr)
    med_spec[:, :, 0] = np.median(m_arr[:, :, :3], axis=-1)
    med_spec[:, :, -1] = np.median(m_arr[:, :, -3:], axis=-1)
    med_spec[:, :, 1:-1] = np.median(
        np.stack([m_arr[:, :, :-2], m_arr[:, :, 1:-1], m_arr[:, :, 2:]], axis=-1), axis=-1
    )
    sig_m = sd[None, None, :] / np.maximum(scale_wg, 1.0)
    valid = (raw < 1000.0) & (raw > 0.5) & (np.abs(m_arr - med_spec) < 6.0 * sig_m + 0.04)

    xs = np.arange(W)
    D = np.zeros((W - 1, W))
    D[np.arange(W - 1), np.arange(W - 1)] = -1.0
    D[np.arange(W - 1), np.arange(1, W)] = 1.0
    DtD = D.T @ D

    R_deconv = np.empty((H, W, K), dtype=np.float64)
    for k in range(K):
        A = np.zeros((W, W), dtype=np.float64)
        for j in range(5):
            src = np.clip(xs + j - 2, 0, W - 1)
            A[xs, src] += psf[:, j, k]
        m_k = m_arr[:, :, k].copy()
        v_k = valid[:, :, k]
        if not np.all(v_k):
            for y in range(H):
                if not np.all(v_k[y]):
                    good = np.where(v_k[y])[0]
                    if len(good) >= 2:
                        m_k[y] = np.interp(xs, good, m_k[y, good])
                    elif len(good) == 1:
                        m_k[y] = m_k[y, good[0]]
                    else:
                        m_k[y] = 0.35
        lam_reg = 0.03
        M = np.linalg.solve(A.T @ A + lam_reg * DtD, A.T)
        R_deconv[:, :, k] = np.clip(m_k @ M.T, 1e-4, 1.5)

    od = -np.log(np.clip(R_deconv, 1e-3, 1.2))
    w0 = np.where(valid, (scale_wg * np.clip(R_deconv, 1e-3, 1.2) / sd[None, None, :]) ** 2, 0.0)
    A0 = np.einsum("hwk,ka,kb->hwab", w0, basis, basis) + 1e-3 * np.eye(5)[None, None]
    b0 = np.einsum("hwk,ka->hwa", w0 * od, basis)
    P = project_P(np.linalg.solve(A0, b0[..., None])[..., 0])

    w_base = (scale_wg / sd[None, None, :]) ** 2
    for _ in range(8):
        R_cur = np.exp(-(P @ basis.T))
        res = R_cur - R_deconv
        u = np.abs(res) / (3.0 * sig_m + 1e-5)
        w = np.where(valid, w_base * np.where(u <= 1.0, 1.0, 1.0 / u), 0.0)
        J_s = -R_cur
        H_mat = np.einsum("hwk,ka,kb->hwab", w * (J_s ** 2), basis, basis) + 1e-4 * np.eye(5)[None, None]
        g_vec = np.einsum("hwk,ka->hwa", w * J_s * res, basis)
        P = project_P(P - np.linalg.solve(H_mat, g_vec[..., None])[..., 0])

    for c in range(5):
        P[..., c] = gaussian_filter(P[..., c], sigma=0.40, mode="nearest")
    return project_P(P)
EOF

python3 - <<'PY'
from pathlib import Path
dp = Path("/workspace/DataPath.py").read_text()
dp = dp.replace(
    '        """Return one positive relative illumination spectrum per scan column."""\n        raise NotImplementedError',
    '        from b_helper import estimate_gain_robust\n        return estimate_gain_robust(self.optics["witness"], self.optics["modes"], float(self.optics["ref"]))',
)
Path("/workspace/DataPath.py").write_text(dp)

rp = Path("/workspace/run_parameter_images.py").read_text()
rp = rp.replace(
    '        """Return native H x W x 5 tissue coefficients."""\n        raise NotImplementedError',
    '        from b_helper import recover_strong_2stage\n        return recover_strong_2stage(path, mixed, gain)',
)
Path("/workspace/run_parameter_images.py").write_text(rp)
PY

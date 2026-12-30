#!/usr/bin/env bash
# Control 3: decoupled-no-psf (valid AST + robust witness gain + pixel-wise Beer-Lambert ignoring PSF)
cat > /workspace/b_helper.py <<'EOF'
import numpy as np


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


def recover_decoupled_no_psf(path, mixed, gain):
    raw = path.raw.astype(np.float64)
    white = path.calibration.white_image.astype(np.float64)
    dark = path.calibration.dark_image.astype(np.float64)
    basis = path.optics["basis"]
    sd = path.optics["sd"]
    H, W, K = raw.shape
    scale_wg = white * gain[None]
    obs = raw - dark
    valid = (raw < 1022.5) & (raw > 0.5) & (obs > 1.0)
    m_safe = np.clip(obs / np.maximum(scale_wg, 1e-6), 1e-3, 1.5)
    od = -np.log(m_safe)
    w0 = np.where(valid, (scale_wg * m_safe / sd[None, None, :]) ** 2, 0.0)
    A0 = np.einsum("hwk,ka,kb->hwab", w0, basis, basis) + 1e-3 * np.eye(5)[None, None]
    b0 = np.einsum("hwk,ka->hwa", w0 * od, basis)
    P = project_P(np.linalg.solve(A0, b0[..., None])[..., 0])
    inv_sd2 = 1.0 / (sd[None, None, :] ** 2)
    for _ in range(8):
        R = np.exp(-(P @ basis.T))
        res = scale_wg * R - obs
        u = np.abs(res) / (3.0 * sd[None, None, :])
        w = np.where(raw < 1022.5, inv_sd2 * np.where(u <= 1.0, 1.0, 1.0 / u), 0.0)
        J_scale = -scale_wg * R
        H_mat = np.einsum("hwk,ka,kb->hwab", w * (J_scale ** 2), basis, basis) + 1e-4 * np.eye(5)[None, None]
        g_vec = np.einsum("hwk,ka->hwa", w * J_scale * res, basis)
        P = project_P(P - np.linalg.solve(H_mat, g_vec[..., None])[..., 0])
    return P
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
    '        from b_helper import recover_decoupled_no_psf\n        return recover_decoupled_no_psf(path, mixed, gain)',
)
Path("/workspace/run_parameter_images.py").write_text(rp)
PY

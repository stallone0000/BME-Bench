#!/usr/bin/env bash
# Control 5: strong-coupled-avg-psf (full coupled nonlinear MAP solver, but approximates PSF with wavelength-averaged PSF)
cat > /workspace/b_helper.py <<'EOF'
import numpy as np
from scipy.optimize import minimize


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


def recover_coupled_avg_psf(path, mixed, gain):
    raw = path.raw.astype(np.float64)
    white = path.calibration.white_image.astype(np.float64)
    dark = path.calibration.dark_image.astype(np.float64)
    basis = path.optics["basis"]
    # Shortcut: ignore wavelength dependence of PSF (average over wavelength)
    psf_avg = np.broadcast_to(path.optics["psf"].mean(axis=-1, keepdims=True), path.optics["psf"].shape)
    sd = path.optics["sd"]
    H, W, K = raw.shape

    scale_wg = white * gain[None]
    obs = raw - dark
    inv_sd = 1.0 / sd[None, None, :]

    valid = (raw < 1022.5) & (raw > 0.5) & (obs > 1.0)
    m_safe = np.clip(obs / np.maximum(scale_wg, 1e-6), 1e-3, 1.5)
    od = -np.log(m_safe)
    w0 = np.where(valid, (scale_wg * m_safe * inv_sd) ** 2, 0.0)
    A0 = np.einsum("hwk,ka,kb->hwab", w0, basis, basis) + 1e-3 * np.eye(5)[None, None]
    b0 = np.einsum("hwk,ka->hwa", w0 * od, basis)
    P = project_P(np.linalg.solve(A0, b0[..., None])[..., 0])
    inv_sd2 = inv_sd ** 2
    for _ in range(5):
        R = np.exp(-(P @ basis.T))
        res = scale_wg * R - obs
        u = np.abs(res) / (3.0 * sd[None, None, :])
        w = np.where(raw < 1022.5, inv_sd2 * np.where(u <= 1.0, 1.0, 1.0 / u), 0.0)
        J_s = -scale_wg * R
        H_m = np.einsum("hwk,ka,kb->hwab", w * (J_s ** 2), basis, basis) + 1e-4 * np.eye(5)[None, None]
        g_v = np.einsum("hwk,ka->hwa", w * J_s * res, basis)
        P = project_P(P - np.linalg.solve(H_m, g_v[..., None])[..., 0])

    xs = np.arange(W)
    src_idx = np.clip(xs[:, None] + np.arange(-2, 3)[None, :], 0, W - 1)
    A_psf = np.zeros((K, W, W), dtype=np.float64)
    for j in range(5):
        A_psf[:, xs, src_idx[:, j]] += psf_avg[:, j, :].T
    A_psf_T = np.transpose(A_psf, (0, 2, 1))

    sat_high = raw >= 1022.5
    sat_low = raw <= 0.5
    reg_lam = np.array([95.0, 82.0, 34.0, 34.0, 56.0], dtype=np.float64)
    reg_delta = np.array([0.015, 0.018, 0.025, 0.025, 0.020], dtype=np.float64)

    def fg(pf, d_dat, use_cauchy):
        Pc = pf.reshape(H, W, 5)
        R = np.exp(-(Pc @ basis.T))
        Rb = np.transpose(np.transpose(R, (2, 0, 1)) @ A_psf_T, (1, 2, 0))
        I_pred = scale_wg * Rb
        res = (I_pred - obs) * inv_sd
        md = (~sat_high) & (~(sat_low & (I_pred + dark <= 0.5)))

        if use_cauchy:
            r2 = (res / d_dat) ** 2
            val = 0.5 * (d_dat ** 2) * np.log1p(r2)
            dr = res / (1.0 + r2)
        else:
            ar = np.abs(res)
            q = ar <= d_dat
            val = np.where(q, 0.5 * res ** 2, d_dat * (ar - 0.5 * d_dat))
            dr = np.where(q, res, d_dat * np.sign(res))

        loss = float(np.sum(np.where(md, val, 0.0)))
        g_R = np.transpose(np.transpose(np.where(md, dr, 0.0) * inv_sd * scale_wg, (2, 0, 1)) @ A_psf, (1, 2, 0))
        gP = (g_R * (-R)) @ basis

        for diff, axis in ((Pc[:, 1:, :] - Pc[:, :-1, :], 1), (Pc[1:, :, :] - Pc[:-1, :, :], 0)):
            d = reg_delta[None, None, :]
            l = reg_lam[None, None, :]
            ad = np.abs(diff)
            q = ad <= d
            loss += float(np.sum(l * np.where(q, 0.5 * (diff ** 2) / d, ad - 0.5 * d)))
            gd = l * np.where(q, diff / d, np.sign(diff))
            if axis == 1:
                gP[:, 1:, :] += gd
                gP[:, :-1, :] -= gd
            else:
                gP[1:, :, :] += gd
                gP[:-1, :, :] -= gd

        return loss, gP.ravel()

    bounds = [(0.0, 1.0)] * (H * W * 5)
    r1 = minimize(fg, P.ravel(), args=(3.0, False), method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 60, "ftol": 1e-11})
    r2 = minimize(fg, r1.x, args=(3.5, True), method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 75, "ftol": 1e-11})
    return project_P(r2.x.reshape(H, W, 5))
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
    '        from b_helper import recover_coupled_avg_psf\n        return recover_coupled_avg_psf(path, mixed, gain)',
)
Path("/workspace/run_parameter_images.py").write_text(rp)
PY

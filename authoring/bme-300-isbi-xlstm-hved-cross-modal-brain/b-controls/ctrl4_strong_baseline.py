"""Control 4: Strong competent classical baseline (2-step IRLS quadratic bias + Fourier
de-ghosting + Rician debiasing + local heteroscedastic sd + 3D Potts MRF refinement
without joint forward-PSF likelihood deconvolution or exact PairedGate inversion).
"""
import pathlib

HELPER_CODE = """\"\"\"Competent classical helper for strong baseline control.\"\"\"
import math
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import convolve1d, gaussian_filter


def _quad_basis(shape):
    D, H, W = shape
    z = np.linspace(-1.0, 1.0, D, dtype=np.float64)[:, None, None]
    y = np.linspace(-1.0, 1.0, H, dtype=np.float64)[None, :, None]
    x = np.linspace(-1.0, 1.0, W, dtype=np.float64)[None, None, :]
    ones = np.ones(shape, dtype=np.float64)
    B = np.stack([
        ones,
        np.broadcast_to(z, shape),
        np.broadcast_to(y, shape),
        np.broadcast_to(x, shape),
        np.broadcast_to(z * z, shape),
        np.broadcast_to(y * y, shape),
        np.broadcast_to(x * x, shape),
        np.broadcast_to(z * y, shape),
        np.broadcast_to(z * x, shape),
        np.broadcast_to(y * x, shape),
    ], axis=-1).reshape(-1, 10)
    return B


def _fit_quad_irls(scan_c, atlas_c, B, n_iter=6):
    # Robust Huber/Tukey IRLS on log(scan / atlas) focusing on unaffected parenchyma
    valid = (scan_c > 0.03) & (atlas_c > 0.05)
    y_obs = np.log(np.maximum(scan_c, 0.02) / np.maximum(atlas_c, 0.05)).reshape(-1)
    w = valid.astype(np.float64).reshape(-1)
    coef = np.zeros(10, dtype=np.float64)
    coef[0] = float(np.median(y_obs[w > 0])) if np.any(w > 0) else 0.0
    for it in range(n_iter):
        pred = B @ coef
        r = y_obs - pred
        med_r = float(np.median(np.abs(r[w > 0]))) + 1e-4
        scale = max(1.4826 * med_r, 0.035)
        u = np.abs(r) / (2.2 * scale)
        rw = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
        weights = (valid.reshape(-1).astype(np.float64)) * rw + 1e-6
        BtW = B.T * weights[None, :]
        A = BtW @ B + 1e-4 * np.eye(10)
        b = BtW @ y_obs
        coef = np.linalg.solve(A, b)
    log_g = np.clip((B @ coef).reshape(scan_c.shape), -0.45, 0.45)
    return log_g


def _deghost_y(scan_c, gain_atlas, mask_normal):
    # Search 1-sided and symmetric 2-sided ghosts along y using normal parenchyma residual
    Y = scan_c.shape[1]
    half = Y // 2
    res = scan_c - gain_atlas
    w = mask_normal.astype(np.float64)
    if w.sum() < 100:
        return scan_c, 0, False, 0.0

    best_score = float(np.sum(w * res * res))
    best = (0, False, 0.0)

    # 1-sided search d in 1..Y-1
    for d in range(1, Y):
        shifted = np.roll(gain_atlas, shift=d, axis=1)
        denom = float(np.sum(w * shifted * shifted)) + 1e-8
        alpha = float(np.sum(w * res * shifted)) / denom
        alpha = float(np.clip(alpha, -0.215, 0.215))
        err = res - alpha * shifted
        sc = float(np.sum(w * err * err))
        if sc < best_score:
            best_score = sc
            best = (d, False, alpha)

    # Symmetric 2-sided search d in 1..half-1
    for d in range(1, half):
        shifted = np.roll(gain_atlas, shift=d, axis=1) + np.roll(gain_atlas, shift=-d, axis=1)
        denom = float(np.sum(w * shifted * shifted)) + 1e-8
        alpha = float(np.sum(w * res * shifted)) / denom
        alpha = float(np.clip(alpha, -0.107, 0.107))
        err = res - alpha * shifted
        sc = float(np.sum(w * err * err))
        if sc < best_score:
            best_score = sc
            best = (d, True, alpha)

    d, two_sided, alpha = best
    if d == 0 or abs(alpha) < 0.015:
        return scan_c, 0, False, 0.0

    # Exact linear de-ghosting via 1D FFT along y
    freqs = np.arange(Y, dtype=np.float64)
    omega = 2.0 * np.pi * freqs / float(Y)
    if two_sided:
        H = 1.0 + 2.0 * alpha * np.cos(omega * d)
    else:
        H = 1.0 + alpha * np.exp(-1j * omega * d)
    # Regularized inversion
    F_scan = np.fft.fft(scan_c, axis=1)
    inv_H = np.conj(H) / (np.abs(H) ** 2 + 1e-6)
    deghosted = np.fft.ifft(F_scan * inv_H[None, :, None], axis=1).real
    return deghosted, d, two_sided, alpha


def calibrate_strong(scan, atlas, present, signature, noise, psf):
    scan_np = scan.numpy().astype(np.float64)
    atlas_np = atlas.numpy().astype(np.float64)
    present_np = present.numpy().astype(bool)
    noise_np = noise.numpy().astype(np.float64)
    shape = scan_np.shape[1:]
    B = _quad_basis(shape)

    delta_out = np.zeros_like(scan_np, dtype=np.float32)
    sd_out = np.ones_like(scan_np, dtype=np.float32)

    for c in range(4):
        if not present_np[c]:
            sd_out[c] = float(np.clip(noise_np[c], 0.005, 1.0))
            continue
        sc = scan_np[c]
        at = atlas_np[c]
        sig_nom = float(noise_np[c])

        # Step 1: Rician debiasing using nominal noise
        sc_deb = np.sqrt(np.maximum(sc * sc - 2.0 * sig_nom * sig_nom, 1e-6))

        # Step 2: Initial IRLS quadratic log-gain fit
        log_g = _fit_quad_irls(sc_deb, at, B, n_iter=6)
        G = np.exp(log_g)
        gain_at = G * at

        # Identify likely normal parenchyma for ghost estimation
        r0 = np.abs(sc_deb - gain_at)
        thr = max(2.2 * float(np.median(r0)), 0.06)
        normal_mask = r0 < thr

        # Step 3: De-ghost along y and refit quadratic log-gain once
        sc_dg, _, _, _ = _deghost_y(sc_deb, gain_at, normal_mask)
        log_g2 = _fit_quad_irls(np.maximum(sc_dg, 0.01), at, B, n_iter=6)
        G2 = np.exp(log_g2)

        delta_c = sc_dg / G2 - at
        delta_out[c] = np.clip(delta_c, -2.0, 2.0).astype(np.float32)

        # Estimate local noise std via smoothed high-pass residual on normal-like voxels
        hp = delta_c - gaussian_filter(delta_c, sigma=1.2, mode="reflect")
        local_var = gaussian_filter(hp * hp, sigma=3.5, mode="reflect") * 1.45
        local_sd = np.sqrt(np.maximum(local_var, (0.55 * sig_nom / G2) ** 2))
        lo_sd = 0.55 * sig_nom / np.maximum(G2, 0.5)
        hi_sd = 1.75 * sig_nom / np.maximum(G2, 0.5)
        local_sd = np.clip(local_sd, lo_sd, hi_sd)
        sd_out[c] = np.clip(local_sd, 0.005, 1.0).astype(np.float32)

    return torch.from_numpy(delta_out), torch.from_numpy(sd_out)


def _blur3d(arr, psf):
    r = int(math.floor(4.0 * psf + 0.5))
    k = np.exp(-0.5 * (np.arange(-r, r + 1, dtype=np.float64) / psf) ** 2)
    k /= k.sum()
    out = convolve1d(arr, k, axis=0, mode="reflect")
    out = convolve1d(out, k, axis=1, mode="reflect")
    out = convolve1d(out, k, axis=2, mode="reflect")
    return out


def decode_strong(delta, sd, present, signature, psf, local, context):
    # Competent classical 3D Potts MRF mean-field inference + Gaussian blur for synthesis
    # Does NOT perform joint forward-PSF likelihood deconvolution or exact PairedGate inversion.
    delta_np = delta.numpy().astype(np.float64)
    sd_np = sd.numpy().astype(np.float64)
    present_np = present.numpy().astype(bool)
    sig_np = signature.numpy().astype(np.float64)  # (5, 4)
    loc_np = local.numpy().astype(np.float64)
    ctx_np = context.numpy().astype(np.float64)
    shape = delta_np.shape[1:]

    # Voxelwise Gaussian log-likelihood over acquired channels
    log_lik = np.zeros((5, *shape), dtype=np.float64)
    for c in range(4):
        if not present_np[c]:
            continue
        var = sd_np[c] ** 2 + 0.018 ** 2
        for k in range(5):
            diff = delta_np[c] - sig_np[k, c]
            log_lik[k] += -0.5 * (diff * diff) / var

    # Weak class prior favoring unaffected parenchyma outside central lesion
    prior = np.array([0.8, -0.3, 0.0, -0.35, -0.45], dtype=np.float64)[:, None, None, None]
    log_p = log_lik + prior + 0.4 * np.log(np.maximum(ctx_np, 1e-4))
    log_p -= log_p.max(axis=0, keepdims=True)
    q = np.exp(log_p)
    q /= q.sum(axis=0, keepdims=True)

    # 6 iterations of 3D Potts MRF mean-field updates
    beta = 1.6
    for _ in range(6):
        neigh = np.zeros_like(q)
        for k in range(5):
            neigh[k] = gaussian_filter(q[k], sigma=1.0, mode="reflect")
        logits = log_lik + prior + beta * neigh + 0.25 * np.log(np.maximum(ctx_np, 1e-4))
        logits -= logits.max(axis=0, keepdims=True)
        q = np.exp(logits)
        q /= q.sum(axis=0, keepdims=True)

    # Blurred fractions for synthesis, sharp probabilities for tissue
    syn = np.empty_like(q)
    for k in range(5):
        syn[k] = _blur3d(q[k], float(psf))
    syn = np.clip(syn, 0.0, 1.0)
    syn /= np.maximum(syn.sum(axis=0, keepdims=True), 1e-8)

    tis = np.clip(q, 0.0, 1.0)
    tis /= np.maximum(tis.sum(axis=0, keepdims=True), 1e-8)
    return torch.from_numpy(syn.astype(np.float32)), torch.from_numpy(tis.astype(np.float32))
"""

FUSION_EXT = """
    @staticmethod
    def calibrate(scan, atlas, present, signature, noise, psf):
        \"\"\"Strong classical 2-step IRLS bias + Fourier de-ghosting + Rician calibration.\"\"\"
        from strong_baseline_helper import calibrate_strong
        return calibrate_strong(scan, atlas, present, signature, noise, psf)
"""

BRANCHES_EXT = """
    @staticmethod
    def decode(delta, sd, present, signature, psf, local, context):
        \"\"\"Strong classical 3D Potts MRF + PSF-blurred synthesis.\"\"\"
        from strong_baseline_helper import decode_strong
        return decode_strong(delta, sd, present, signature, psf, local, context)
"""


def apply(workspace: pathlib.Path) -> None:
    (workspace / "strong_baseline_helper.py").write_text(HELPER_CODE, encoding="utf-8")
    for fname, ext in [("fusion.py", FUSION_EXT), ("branches.py", BRANCHES_EXT)]:
        p = workspace / fname
        raw = p.read_text(encoding="utf-8")
        marker = "# Extension\n"
        idx = raw.index(marker) + len(marker)
        p.write_text(raw[:idx] + ext.lstrip("\n"), encoding="utf-8")

"""Control 4 (strong-competent-baseline):
Genuinely strong, bug-free classical MRI + deformable registration implementation:
- Volume.recover:
  * Uses stationary shot 0 as reference across repeats & frames
  * Estimates sub-pixel static offsets (dy0, dx0) for shots 1..3 via multi-start grid + Huber refinement
    against repeat-0/shot-0 reference (ignores sinusoidal cardiac-phase shot variation OR uses static shot offsets)
  * Robust outlier-rejected combination across the 2 repeats (flags |k0 - k1| > 3.5*sqrt(2)*sigma)
  * Spatiotemporal (t, y, x) empirical Wiener shrinkage denoiser
- CineInterpolator.forward:
  * Symmetric fluid Demons deformable registration between adjacent slices xt_1 and xt_2
  * Warps both endpoints to the midpoint (w1, w2) and encodes latent xt = vae_encode(0.5*(w1+w2))
  * Feeds (w1, w2, xt) directly into the frozen diffusion engine WITHOUT engine-bias inversion
    and WITHOUT multi-slice curved z-trajectory modeling.
"""
from pathlib import Path
import shutil

HELPER_CODE = r'''import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize

def _freq_grid():
    idx = np.arange(64, dtype=np.float64)
    f = np.where(idx < 32, idx / 64.0, (idx - 64.0) / 64.0)
    return f[:, None], f[None, :]

def recover_strong_baseline(k, shot, sigma):
    fv, fu = _freq_grid()
    k64 = k.astype(np.complex128)  # (2, 5, 8, 64, 64)
    out = np.zeros((5, 8, 64, 64), dtype=np.float64)

    for s in range(5):
        # Step 1: Build shot-0 reference rows from both repeats
        # Average repeats for shot-0 rows first (robustly if both have shot 0 on a row)
        # Better: estimate each (r, m) static offset (dy, dx) against all rows where OTHER repeat has shot 0
        # Wait: every 4-row block has shot 0 once in r=0 and once in r=1, AND we can also use image-space
        # cross-correlation of shot-m sub-image vs shot-0 sub-image!
        # Since every 4-row block has 1 row of shot m, sub-image has 4-fold aliasing (period 16 px in y),
        # which is > 2 * 4.5 = 9 px, so offsets up to +-4.5 px are completely unambiguous in the central +-7 px!
        dy_est = np.zeros((2, 4), dtype=np.float64)
        dx_est = np.zeros((2, 4), dtype=np.float64)

        # Build shot-0 combined k-space (using both repeats' shot-0 rows, outlier-screened)
        # For each repeat r, compare shot m vs shot 0 via cross-correlation of low-pass sub-images
        for r in range(2):
            m0 = (shot[r, s] == 0)  # (64,)
            # Coarse reference from both repeats' shot 0
            m0_other = (shot[1 - r, s] == 0)
            # Zero-filled image from shot 0 (summed over all 8 frames power or frame-by-frame)
            k0_r = np.zeros((8, 64, 64), dtype=np.complex128)
            k0_r[:, m0, :] = k64[r, s][:, m0, :]
            # Reject extreme outliers before motion estimation (magnitude > median + 6*MAD or > 0.35 in outer k)
            rad = np.hypot(fv, fu)
            outer = rad > 0.12
            med0 = np.median(np.abs(k0_r[:, m0, :]))
            k0_r = np.where((np.abs(k0_r) > 6.0 * max(sigma, med0)) & outer[None, :, :], 0.0, k0_r)
            im0 = np.fft.ifft2(k0_r, axes=(-2, -1), norm="ortho").real  # (8, 64, 64)

            for m in (1, 2, 3):
                mm = (shot[r, s] == m)
                km_r = np.zeros((8, 64, 64), dtype=np.complex128)
                km_r[:, mm, :] = k64[r, s][:, mm, :]
                km_r = np.where((np.abs(km_r) > 6.0 * max(sigma, med0)) & outer[None, :, :], 0.0, km_r)
                imm = np.fft.ifft2(km_r, axes=(-2, -1), norm="ortho").real
                # Phase/cross-correlation in image space averaged over t (periodic 16 in y, 64 in x)
                # Search integer grid dy in [-5, 5], dx in [-5, 5] using normalized correlation
                best_val = -1e18
                best_d = (0.0, 0.0)
                # Fast FFT cross-correlation summed over t
                cc = np.fft.ifft2(
                    np.sum(np.fft.fft2(imm, axes=(-2, -1)) * np.conj(np.fft.fft2(im0, axes=(-2, -1))), axis=0)
                ).real
                for dy_i in range(-5, 6):
                    for dx_i in range(-5, 6):
                        val = cc[dy_i % 64, dx_i % 64]
                        if val > best_val:
                            best_val = val
                            best_d = (float(dy_i), float(dx_i))

                # Sub-pixel refinement in k-space using Huber loss on overlapping/aliased energy:
                # Actually refine (dy, dx) by minimizing Huber distance between shifted shot-m k-space
                # and the opposite repeat's shot-0 rows + smoothness!
                # Even simpler & cleaner: maximize real cross-correlation with exact Fourier shift
                # between imm_shifted(-dy,-dx) and im0!
                Km_f = np.fft.fft2(imm, axes=(-2, -1), norm="ortho")
                K0_f = np.fft.fft2(im0, axes=(-2, -1), norm="ortho")
                # Weight low-mid frequencies where signal dominates
                w_freq = np.exp(-((fv ** 2 + fu ** 2) / (2 * 0.22 ** 2)))
                cross = np.sum(Km_f * np.conj(K0_f), axis=0) * w_freq
                def obj(params):
                    dy, dx = params
                    ph = np.exp(2j * np.pi * (fv * dy + fu * dx))
                    return -float(np.sum((cross * ph).real))
                res = minimize(obj, best_d, method="Powell", bounds=[(-4.6, 4.6), (-4.6, 4.6)], options={"xtol": 1e-3, "ftol": 1e-6})
                dy_est[r, m], dx_est[r, m] = res.x

        # Step 2: Motion-compensate both repeats with static (dy_est, dx_est)
        k_corr = np.zeros_like(k64[:, s])  # (2, 8, 64, 64)
        for r in range(2):
            row_ids = shot[r, s]
            dy_row = dy_est[r, row_ids][:, None]
            dx_row = dx_est[r, row_ids][:, None]
            ph_inv = np.exp(2j * np.pi * (fv * dy_row + fu * dx_row))
            k_corr[r] = k64[r, s] * ph_inv[None, :, :]

        # Step 3: Robust outlier rejection combining the 2 repeats
        diff = np.abs(k_corr[0] - k_corr[1])
        thr = 3.8 * np.sqrt(2.0) * sigma
        # Where repeats disagree strongly, pick the one closer to local (t) median
        t_med = np.median(k_corr.real, axis=1, keepdims=True) + 1j * np.median(k_corr.imag, axis=1, keepdims=True)
        d0 = np.abs(k_corr[0] - t_med[0])
        d1 = np.abs(k_corr[1] - t_med[1])
        k_avg = 0.5 * (k_corr[0] + k_corr[1])
        bad = diff > thr
        k_comb = np.where(bad, np.where(d0 <= d1, k_corr[0], k_corr[1]), k_avg)

        # Step 4: Spatiotemporal (t, y, x) empirical Wiener denoising in Fourier domain
        img_raw = np.fft.ifft2(k_comb, axes=(-2, -1), norm="ortho").real  # (8, 64, 64)
        F3 = np.fft.fftn(img_raw, axes=(0, 1, 2), norm="ortho")
        noise_var = (sigma ** 2) / 2.0
        power = np.abs(F3) ** 2
        # Smooth power estimate slightly to avoid overfitting noise spikes
        gain = np.maximum(0.0, power - 1.15 * noise_var) / (power + 1e-12)
        img_den = np.fft.ifftn(F3 * gain, axes=(0, 1, 2), norm="ortho").real
        out[s] = np.clip(img_den, 0.0, 1.0)

    return torch.from_numpy(np.ascontiguousarray(out.astype(np.float32)))


def _demons_warp_pair(im1, im2, iters=20, sigma_f=2.0):
    H, W = im1.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    ux = np.zeros((H, W), dtype=np.float64)
    uy = np.zeros((H, W), dtype=np.float64)
    for _ in range(iters):
        w1 = map_coordinates(im1, [yy - 0.5 * uy, xx - 0.5 * ux], order=1, mode="nearest")
        w2 = map_coordinates(im2, [yy + 0.5 * uy, xx + 0.5 * ux], order=1, mode="nearest")
        diff = w2 - w1
        gy1, gx1 = np.gradient(w1)
        gy2, gx2 = np.gradient(w2)
        gx = 0.5 * (gx1 + gx2)
        gy = 0.5 * (gy1 + gy2)
        denom = gx * gx + gy * gy + diff * diff + 0.02
        ux = gaussian_filter(ux - 1.15 * diff * gx / denom, sigma_f)
        uy = gaussian_filter(uy - 1.15 * diff * gy / denom, sigma_f)
    w1 = np.clip(map_coordinates(im1, [yy - 0.5 * uy, xx - 0.5 * ux], order=3, mode="nearest"), 0.0, 1.0)
    w2 = np.clip(map_coordinates(im2, [yy + 0.5 * uy, xx + 0.5 * ux], order=3, mode="nearest"), 0.0, 1.0)
    return w1.astype(np.float32), w2.astype(np.float32)


def interp_strong_baseline(xt_1, xt_2, level):
    from prior import Codec
    b, c, n, h, w = xt_1.shape
    p1s, p2s = [], []
    iters = 22 if level == 0 else 12
    for t in range(b):
        for j in range(n):
            im1 = xt_1[t, 0, j].numpy().astype(np.float64)
            im2 = xt_2[t, 0, j].numpy().astype(np.float64)
            w1, w2 = _demons_warp_pair(im1, im2, iters=iters, sigma_f=2.0)
            p1s.append(w1)
            p2s.append(w2)
    pair = torch.from_numpy(np.stack([np.stack(p1s), np.stack(p2s)], axis=1)).clamp(0.0, 1.0).contiguous()
    codec = Codec()
    mid = 0.5 * (pair[:, 0:1] + pair[:, 1:2])
    xt = codec.encode_stage_2_inputs(mid).clamp(-10.0, 10.0).contiguous()
    return pair, xt
'''

def apply_control(ws: Path, src_env: Path):
    for f in src_env.iterdir():
        if f.is_file():
            shutil.copy2(f, ws / f.name)
    (ws / "baseline_helper.py").write_text(HELPER_CODE, encoding="utf-8")

    m_txt = (ws / "models.py").read_text(encoding="utf-8")
    m_txt = m_txt.replace(
        'raise NotImplementedError("acquisition recovery")',
        'from baseline_helper import recover_strong_baseline\n        return recover_strong_baseline(k, shot, sigma)'
    )
    (ws / "models.py").write_text(m_txt, encoding="utf-8")

    g_txt = (ws / "general.py").read_text(encoding="utf-8")
    g_txt = g_txt.replace(
        'raise NotImplementedError("cine conditioning")',
        'from baseline_helper import interp_strong_baseline\n        return interp_strong_baseline(xt_1, xt_2, level)'
    )
    (ws / "general.py").write_text(g_txt, encoding="utf-8")

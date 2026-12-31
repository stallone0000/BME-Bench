"""Blind calibration of our independent 12-regime generator against genie, controls, and a blind joint solver."""

import sys
import time
import math
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/bcontrols")

from model.PSG_Decoder import PSG_Decoder, synthesis
from model.losses import loss_recon_val, sim_loss, loss_cont
from hidden_generator import REGIMES, generate_regime_batch, MIN_LAG, MAX_LAG, NUM_LAGS, EPOCH_LEN, PATCH_LEN

LIMITS_POOLED = {
    "neural": 0.00569,
    "chin": 0.00512,
    "flow": 0.00440,
    "shape": 0.0287,
    "contrast": 0.0306,
}
LIMITS_REGIME = {
    "neural": 0.01012,
    "chin": 0.00915,
    "flow": 0.00813,
    "shape": 0.050,
    "contrast": 0.0424,
}


def score_batch(X: torch.Tensor, mask: torch.Tensor, R: torch.Tensor) -> dict:
    """Compute exact CONTRACT.md metrics from decoded masked banks R (2B, 5, 3000)."""
    B = X.shape[0]
    R0 = R[0::2]
    R1 = R[1::2]
    Y = R0 + R1
    T0 = X * mask[0::2]
    T1 = X * mask[1::2]

    per_ch, _ = loss_recon_val(X, Y)
    neural = (float(per_ch[0]) + float(per_ch[1]) + float(per_ch[2])) / 3.0
    chin = float(per_ch[3])
    flow = float(per_ch[4])

    shape = 0.5 * (float(sim_loss(T0, R0).item()) + float(sim_loss(T1, R1).item()))
    H_R = loss_cont(R0, R1, margin=0.5, detail=True)
    H_T = loss_cont(T0, T1, margin=0.5, detail=True)
    contrast = float((H_R - H_T).abs().mean().item())

    # Airflow safeguard (float64)
    X_flow = X[:, 4, :].to(torch.float64).view(B, 10, 300)
    Y_flow = Y[:, 4, :].to(torch.float64).view(B, 10, 300)
    t_rms = torch.sqrt((X_flow * X_flow).mean(dim=-1))
    p_rms = torch.sqrt((Y_flow * Y_flow).mean(dim=-1))
    reversals = 0
    total_pairs = 0
    for b in range(B):
        lows = torch.where(t_rms[b] <= 0.25)[0]
        highs = torch.where(t_rms[b] >= 0.90)[0]
        if len(lows) > 0 and len(highs) > 0:
            total_pairs += int(len(lows) * len(highs))
            diff = p_rms[b, lows][:, None] - p_rms[b, highs][None, :]
            reversals += int((diff >= 0.0).sum().item())

    return {
        "neural": neural,
        "chin": chin,
        "flow": flow,
        "shape": shape,
        "contrast": contrast,
        "reversals": reversals,
        "pairs": total_pairs,
    }


def _lag_matrix_np(w: np.ndarray) -> np.ndarray:
    """Build (3000, 12) lag matrix for lags -3..+8 (zero-padded outside epoch)."""
    n = w.shape[0]
    W = np.zeros((n, NUM_LAGS), dtype=np.float64)
    for k in range(NUM_LAGS):
        d = k + MIN_LAG
        if d == 0:
            W[:, k] = w
        elif d > 0:
            W[d:, k] = w[:-d]
        else:
            W[:d, k] = w[-d:]
    return W


def _project_dct(rec: torch.Tensor, synth: torch.Tensor, dec: PSG_Decoder, mask: torch.Tensor) -> torch.Tensor:
    """Encode reconstructed (2B, 5, 3000) through DCT synthesis & fixed decoder."""
    # patches: (2B, 5, 10, 300) -> coeffs (2B, 5, 10, 240) -> (2B, 5, 2400)
    B2, C, L = rec.shape
    p = rec.view(B2, C, 10, 300)
    z = torch.matmul(p, synth).reshape(B2, C, 2400)
    return dec(z) * mask


def solve_decoupled_static(x: torch.Tensor, mask: torch.Tensor, witness: torch.Tensor) -> torch.Tensor:
    """Control 3: Per-channel static 12-tap FIR OLS (no time-varying gain, no cross-channel bank sharing)."""
    x_np = x.numpy().astype(np.float64)
    m_np = mask.numpy().astype(np.float64)
    w_np = witness.numpy().astype(np.float64)
    out = np.zeros_like(x_np)
    for r in range(x_np.shape[0]):
        W = _lag_matrix_np(w_np[r])
        for c in range(5):
            obs = m_np[r, c] > 0.5
            Wo = W[obs]
            yo = x_np[r, c, obs]
            A = Wo.T @ Wo + 1e-3 * np.eye(NUM_LAGS)
            h = np.linalg.solve(A, Wo.T @ yo)
            out[r, c] = (x_np[r, c] - W @ h) * m_np[r, c]
    return torch.from_numpy(out.astype(np.float32))


def solve_strong_per_channel_rls(x: torch.Tensor, mask: torch.Tensor, witness: torch.Tensor) -> torch.Tensor:
    """Control 4a: Competent per-channel sliding-window / patch-wise regularized FIR + mild Wiener denoise."""
    x_np = x.numpy().astype(np.float64)
    m_np = mask.numpy().astype(np.float64)
    w_np = witness.numpy().astype(np.float64)
    out = np.zeros_like(x_np)
    for r in range(x_np.shape[0]):
        W = _lag_matrix_np(w_np[r])
        for c in range(5):
            obs = m_np[r, c] > 0.5
            # Global static FIR prior per channel
            Wo = W[obs]
            yo = x_np[r, c, obs]
            h_glob = np.linalg.solve(Wo.T @ Wo + 1e-2 * np.eye(NUM_LAGS), Wo.T @ yo)
            u_glob = W @ h_glob
            # Per-patch local gain adaptation (300-sample patch OLS on u_glob)
            res = np.zeros(EPOCH_LEN, dtype=np.float64)
            for p in range(10):
                s, e = p * 300, (p + 1) * 300
                if m_np[r, c, s] < 0.5:
                    continue
                up = u_glob[s:e]
                yp = x_np[r, c, s:e]
                # Regularized local gain around 1.0
                denom = np.dot(up, up) + 25.0
                g_p = (np.dot(up, yp) + 25.0) / denom
                res[s:e] = yp - g_p * up
            out[r, c] = res
    return torch.from_numpy(out.astype(np.float32))


def solve_blind_joint(x: torch.Tensor, mask: torch.Tensor, witness: torch.Tensor) -> torch.Tensor:
    """Blind independent prototype solver strictly from CONTRACT.md physics:
    Joint bank-common FIR h_a[-3..8] + per-channel beta_{a,c} + robust TV/Huber bank-common g_a(t).
    """
    from scipy.linalg import solveh_banded

    x_np = x.numpy().astype(np.float64)
    m_np = mask.numpy().astype(np.float64)
    w_np = witness.numpy().astype(np.float64)
    out = np.zeros_like(x_np)

    # Second-difference + first-difference tridiagonal/pentadiagonal helper via IRLS first-diff TV/Huber
    n = EPOCH_LEN

    for r in range(x_np.shape[0]):
        W = _lag_matrix_np(w_np[r])  # (3000, 12)
        Y = x_np[r]  # (5, 3000)
        M = m_np[r]  # (5, 3000)

        # High-pass prefilter for initial FIR estimation (suppresses low-freq flow/EOG/delta interference)
        # Simple 2nd-order diff or high-pass? Note: FIR commutes with linear time-invariant filter when g_a is smooth!
        # Use [1, -1] difference on witness and Y inside each observed patch!
        # Even simpler: start with static rank-1 SVD on per-channel FIR fits using high-passed signals
        H_ch = np.zeros((5, NUM_LAGS), dtype=np.float64)
        for c in range(5):
            # Build interior-of-patch difference mask to avoid patch edge jumps
            dm = (M[c, 1:] > 0.5) & (M[c, :-1] > 0.5)
            dW = W[1:] - W[:-1]
            dY = Y[c, 1:] - Y[c, :-1]
            Wo = dW[dm]
            yo = dY[dm]
            H_ch[c] = np.linalg.solve(Wo.T @ Wo + 1e-2 * np.eye(NUM_LAGS), Wo.T @ yo)

        # Rank-1 SVD of H_ch -> initial beta (5,) and h (12,)
        U_s, S_s, Vt_s = np.linalg.svd(H_ch, full_matrices=False)
        h = Vt_s[0].copy()
        beta = U_s[:, 0] * S_s[0]
        # Fix sign so mean(g) > 0 later
        g = np.ones(n, dtype=np.float64)

        # Channel weights (inverse approximate clean signal variance in residual — flow has lower high-freq power,
        # or dynamically updated from residual variance!)
        ch_w = np.ones(5, dtype=np.float64)

        for it in range(5):
            u = W @ h  # (3000,)
            u_rms = math.sqrt(float(np.mean(u * u))) + 1e-12
            h /= u_rms
            u /= u_rms
            beta *= u_rms

            # Step 1: Estimate bank-common g(t) given (u, beta) via IRLS Huber-regularized smoothing
            # At each sample t: a(t) = sum_c w_c M_{c,t} (beta_c u_t)^2, b(t) = sum_c w_c M_{c,t} (beta_c u_t) Y_{c,t}
            bu2 = (M * (ch_w * beta * beta)[:, None]).sum(axis=0) * (u * u)  # (3000,)
            buy = (M * (ch_w * beta)[:, None] * Y).sum(axis=0) * u  # (3000,)

            # Solve (diag(a) + D1^T diag(lam_edge) D1) g = b with 4 IRLS steps for edge-preserving Huber TV!
            lam_base = 1200.0
            delta = 0.015
            edge_w = np.full(n - 1, lam_base, dtype=np.float64)
            for irls in range(4):
                # Tridiagonal system: main diag = a + edge_w_left + edge_w_right, off diag = -edge_w
                diag = bu2.copy() + 1e-6
                diag[:-1] += edge_w
                diag[1:] += edge_w
                ab = np.zeros((2, n), dtype=np.float64)
                ab[0, 1:] = -edge_w
                ab[1, :] = diag
                g = solveh_banded(ab, buy, lower=False, overwrite_ab=True, overwrite_b=False, check_finite=False)
                dg = np.abs(np.diff(g))
                # Huber / Charbonnier weight: smooth where small, allows sharp contact steps!
                edge_w = lam_base / np.sqrt(1.0 + (dg / delta) ** 2)

            # Enforce positive mean-1 normalization on g
            g = np.clip(g, 0.1, 4.0)
            g_mean = float(np.mean(g))
            if g_mean > 1e-6:
                g /= g_mean
                beta *= g_mean

            # Step 2: Update h (12,) given (g, beta) using all 5 channels jointly!
            # Y_{c,t} ~ (beta_c * g_t) * (W_t @ h)
            # Normal equations: sum_{c,t} w_c M_{c,t} (beta_c g_t)^2 W_t^T W_t h = sum_{c,t} w_c M_{c,t} (beta_c g_t) Y_{c,t} W_t^T
            wt_h = (M * (ch_w * beta * beta)[:, None]).sum(axis=0) * (g * g)  # (3000,)
            rhs_t = (M * (ch_w * beta)[:, None] * Y).sum(axis=0) * g  # (3000,)
            A_h = (W * wt_h[:, None]).T @ W + 1e-4 * np.eye(NUM_LAGS)
            b_h = W.T @ rhs_t
            h = np.linalg.solve(A_h, b_h)
            u = W @ h
            u_rms = math.sqrt(float(np.mean(u * u))) + 1e-12
            h /= u_rms
            u /= u_rms

            # Step 3: Update beta_c (5,) given (g, u)
            gu = g * u
            for c in range(5):
                obs = M[c] > 0.5
                guo = gu[obs]
                beta[c] = float(np.dot(guo, Y[c, obs]) / (np.dot(guo, guo) + 1e-6))

            # Update channel precision weights mildly from residual variance (capped)
            res = (Y - beta[:, None] * gu[None, :]) * M
            for c in range(5):
                obs = M[c] > 0.5
                v = float(np.var(res[c, obs]))
                ch_w[c] = 1.0 / max(v, 0.25)

        gu = g * (W @ h)
        out[r] = (Y - beta[:, None] * gu[None, :]) * M

    return torch.from_numpy(out.astype(np.float32))


def _dct300_matrix() -> np.ndarray:
    t = np.arange(300, dtype=np.float64)
    k = np.arange(300, dtype=np.float64)
    C = np.cos((t[:, None] + 0.5) * (np.pi / 300.0) * k[None, :]) * math.sqrt(2.0 / 300.0)
    C[:, 0] /= math.sqrt(2.0)
    return C  # (300, 300) orthonormal: C.T @ x gives DCT coeffs


def _fit_ar_whiten(res_patches: np.ndarray, order: int = 8) -> np.ndarray:
    """Fit causal AR(order) whitening filter [1, -a1, ..., -ap] from observed (P, 300) patches."""
    # Yule-Walker / least squares on interior samples
    n_p, L = res_patches.shape
    rows = n_p * (L - order)
    X = np.empty((rows, order), dtype=np.float64)
    y = np.empty(rows, dtype=np.float64)
    idx = 0
    for p in range(n_p):
        s = res_patches[p]
        m = L - order
        y[idx : idx + m] = s[order:]
        for k in range(order):
            X[idx : idx + m, k] = s[order - 1 - k : L - 1 - k]
        idx += m
    reg = 1e-3 * float(np.mean(y * y) + 1e-6) * rows
    a = np.linalg.solve(X.T @ X + reg * np.eye(order), X.T @ y)
    filt = np.empty(order + 1, dtype=np.float64)
    filt[0] = 1.0
    filt[1:] = -a
    # Innovation variance
    pred = X @ a
    innov_var = float(np.mean((y - pred) ** 2))
    return filt, max(innov_var, 1e-5)


def _apply_ar_patchwise(sig: np.ndarray, filt: np.ndarray) -> np.ndarray:
    """Apply causal AR whitening filter independently to each 300-sample patch; zero first `order` samples."""
    order = len(filt) - 1
    out = np.zeros_like(sig)
    for p in range(10):
        s0, s1 = p * 300, (p + 1) * 300
        seg = sig[s0:s1]
        conv = np.convolve(seg, filt, mode="valid")  # length 300 - order
        out[s0 + order : s1] = conv
    return out


def solve_blind_joint_whitened(
    x: torch.Tensor,
    mask: torch.Tensor,
    witness: torch.Tensor,
    do_wiener: bool = False,
) -> torch.Tensor:
    """Blind independent GLS + AR-prewhitened joint physical solver strictly from CONTRACT.md."""
    from scipy.linalg import solveh_banded

    C300 = _dct300_matrix()  # (300, 300)
    x_np = x.numpy().astype(np.float64)
    m_np = mask.numpy().astype(np.float64)
    w_np = witness.numpy().astype(np.float64)
    out = np.zeros_like(x_np)
    n = EPOCH_LEN

    # Prior spectral weights per channel in 300-pt DCT (f_k = k / 6 Hz) to bootstrap cleanly
    f_k = np.arange(300, dtype=np.float64) / 6.0
    prior_psd = np.ones((5, 300), dtype=np.float64)
    # EEG0, EEG1: strong <30 Hz, quiet >34 Hz
    prior_psd[0] = np.where(f_k < 32.0, 1.0, 0.01)
    prior_psd[1] = np.where(f_k < 32.0, 1.0, 0.01)
    # EOG: strong <5 Hz, moderate 5-32 Hz, quiet >34 Hz
    prior_psd[2] = np.where(f_k < 5.0, 2.0, np.where(f_k < 32.0, 0.25, 0.01))
    # Chin: quiet <13 Hz & >39 Hz, strong 15-38 Hz
    prior_psd[3] = np.where((f_k >= 14.0) & (f_k <= 39.0), 1.0, 0.01)
    # Flow: strong <3.5 Hz, quiet >5 Hz
    prior_psd[4] = np.where(f_k < 4.5, 3.0, 0.005)

    for r in range(x_np.shape[0]):
        W = _lag_matrix_np(w_np[r])  # (3000, 12)
        Y = x_np[r]  # (5, 3000)
        M = m_np[r]  # (5, 3000)
        obs_patches = [np.where(M[c, ::300] > 0.5)[0] for c in range(5)]

        # Precompute patch-DCT of Y for observed patches
        Y_dct = [Y[c].reshape(10, 300) @ C300 for c in range(5)]  # each (10, 300)

        # Bootstrap per-channel FIR using prior quiet-band DCT weights (exact in DCT domain!)
        H_ch = np.zeros((5, NUM_LAGS), dtype=np.float64)
        W_p = W.reshape(10, 300, NUM_LAGS)
        W_dct = np.matmul(C300.T[None, :, :], W_p)  # (10, 300, 12)
        for c in range(5):
            ps = obs_patches[c]
            inv_s = 1.0 / prior_psd[c]  # (300,)
            # Normal eqs over observed patches
            Wp = W_dct[ps]  # (P, 300, 12)
            Yp = Y_dct[c][ps]  # (P, 300)
            w_flat = np.broadcast_to(inv_s[None, :], Yp.shape).reshape(-1)
            A = (Wp.reshape(-1, NUM_LAGS) * w_flat[:, None]).T @ Wp.reshape(-1, NUM_LAGS) + 1e-3 * np.eye(NUM_LAGS)
            b = (Wp.reshape(-1, NUM_LAGS) * w_flat[:, None]).T @ Yp.reshape(-1)
            H_ch[c] = np.linalg.solve(A, b)

        U_s, S_s, Vt_s = np.linalg.svd(H_ch, full_matrices=False)
        h = Vt_s[0].copy()
        beta = U_s[:, 0] * S_s[0]
        g = np.ones(n, dtype=np.float64)
        psd = prior_psd.copy()

        for it in range(5):
            u = W @ h
            u_rms = math.sqrt(float(np.mean(u * u))) + 1e-12
            h /= u_rms
            u /= u_rms
            beta *= u_rms

            # Current residual -> estimate empirical AR whitening filter & DCT PSD per channel
            gu_cur = g * u
            res = (Y - beta[:, None] * gu_cur[None, :]) * M

            ar_filts = []
            ar_ivars = []
            for c in range(5):
                ps = obs_patches[c]
                res_p = res[c].reshape(10, 300)[ps]
                filt, ivar = _fit_ar_whiten(res_p, order=8)
                ar_filts.append(filt)
                ar_ivars.append(ivar)
                # Empirical DCT PSD (smoothed mildly across frequency bins)
                rdct = res_p @ C300
                emp = np.mean(rdct * rdct, axis=0)
                # 5-bin moving average for stability
                kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15])
                emp_s = np.convolve(emp, kernel, mode="same")
                psd[c] = np.maximum(emp_s, 1e-4)

            # Step 1: Estimate bank-common g(t) using AR-whitened Y and u!
            # Whitening suppresses clean physiology variance ~50-200x while keeping g(t) intact!
            bu2 = np.zeros(n, dtype=np.float64)
            buy = np.zeros(n, dtype=np.float64)
            for c in range(5):
                if abs(beta[c]) < 1e-6:
                    continue
                wf = ar_filts[c]
                prec = 1.0 / ar_ivars[c]
                Yw = _apply_ar_patchwise(Y[c], wf) * M[c]
                uw = _apply_ar_patchwise(u, wf) * M[c]
                b_u = beta[c] * uw
                bu2 += prec * (b_u * b_u)
                buy += prec * (b_u * Yw)

            # Edge-preserving Huber-TV smoothing on g(t) (scales naturally with precision-weighted bu2!)
            lam_base = 8000.0
            delta = 0.015
            edge_w = np.full(n - 1, lam_base, dtype=np.float64)
            for _ in range(5):
                diag = bu2 + 1e-5
                diag[:-1] += edge_w
                diag[1:] += edge_w
                ab = np.zeros((2, n), dtype=np.float64)
                ab[0, 1:] = -edge_w
                ab[1, :] = diag
                g = solveh_banded(ab, buy, lower=False, overwrite_ab=True, overwrite_b=False, check_finite=False)
                dg = np.abs(np.diff(g))
                edge_w = lam_base / np.sqrt(1.0 + (dg / delta) ** 2)

            g = np.clip(g, 0.10, 4.0)
            g_mean = float(np.mean(g))
            if g_mean > 1e-6:
                g /= g_mean
                beta *= g_mean

            # Step 2: Exact DCT-GLS update for h (12,) given (g, beta) — ZERO commutation approximation!
            gW_p = (g[:, None] * W).reshape(10, 300, NUM_LAGS)
            gW_dct = np.matmul(C300.T[None, :, :], gW_p)  # (10, 300, 12)
            A_h = 1e-4 * np.eye(NUM_LAGS)
            b_h = np.zeros(NUM_LAGS, dtype=np.float64)
            for c in range(5):
                ps = obs_patches[c]
                bc = beta[c]
                if abs(bc) < 1e-7:
                    continue
                inv_s = 1.0 / psd[c]
                Gp = gW_dct[ps].reshape(-1, NUM_LAGS)
                Yp = Y_dct[c][ps].reshape(-1)
                w_flat = np.broadcast_to(inv_s[None, :], (len(ps), 300)).reshape(-1)
                A_h += (bc * bc) * ((Gp * w_flat[:, None]).T @ Gp)
                b_h += bc * ((Gp * w_flat[:, None]).T @ Yp)
            h = np.linalg.solve(A_h, b_h)
            u = W @ h
            u_rms = math.sqrt(float(np.mean(u * u))) + 1e-12
            h /= u_rms
            u /= u_rms

            # Step 3: Exact DCT-GLS update for beta_c (5,) given (g, u)
            gu = g * u
            gu_dct = gu.reshape(10, 300) @ C300  # (10, 300)
            for c in range(5):
                ps = obs_patches[c]
                inv_s = 1.0 / psd[c]
                gp = gu_dct[ps]
                yp = Y_dct[c][ps]
                num = float(np.sum((gp * yp) * inv_s[None, :]))
                den = float(np.sum((gp * gp) * inv_s[None, :])) + 1e-8
                beta[c] = num / den

        gu = g * (W @ h)
        clean_r = (Y - beta[:, None] * gu[None, :]) * M

        if do_wiener:
            # Mild empirical Wiener shrinkage in 240-mode DCT using high-freq noise floor (modes 245..295)
            for c in range(5):
                ps = obs_patches[c]
                cdct = clean_r[c].reshape(10, 300)[ps] @ C300
                # Estimate white noise variance from modes 245..295 (40.8..49.2 Hz)
                sig2 = float(np.median(cdct[:, 245:295] ** 2)) / 0.4549  # median of chi^2_1 is 0.4549
                sig2 = float(np.clip(sig2, 0.001, 0.012))
                emp_p = np.mean(cdct * cdct, axis=0)
                emp_p = np.convolve(emp_p, np.array([0.2, 0.6, 0.2]), mode="same")
                gain = np.maximum(emp_p - sig2, 0.0) / np.maximum(emp_p, 1e-8)
                # Keep gain gentle on active bins
                cdct_den = cdct * gain[None, :]
                rec_p = cdct_den @ C300.T
                for idx_p, p in enumerate(ps):
                    clean_r[c, p * 300 : (p + 1) * 300] = rec_p[idx_p]

        out[r] = clean_r

    return torch.from_numpy(out.astype(np.float32))


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    dec = PSG_Decoder().eval()
    synth = synthesis()

    methods = [
        "clean_dct",
        "genie_raw",
        "strong_joint_unwhitened",
        "blind_whitened_raw",
        "blind_whitened_wiener",
    ]
    results = {m: [] for m in methods}

    t0 = time.time()
    for spec in REGIMES:
        batch = generate_regime_batch(spec, batch_size=B, return_truth_params=True)
        X, x, mask, witness, pickup = batch["X"], batch["x"], batch["mask"], batch["witness"], batch["pickup"]

        # clean_dct
        X_bank = torch.empty_like(x)
        X_bank[0::2] = X * mask[0::2]
        X_bank[1::2] = X * mask[1::2]
        R_clean = _project_dct(X_bank, synth, dec, mask)
        results["clean_dct"].append((spec.regime_id, score_batch(X, mask, R_clean)))

        # genie_raw
        R_genie = _project_dct(x - pickup, synth, dec, mask)
        results["genie_raw"].append((spec.regime_id, score_batch(X, mask, R_genie)))

        # strong_joint_unwhitened (competent joint bank FIR+g solver WITHOUT spectral prewhitening!)
        R_jnt = _project_dct(solve_blind_joint(x, mask, witness), synth, dec, mask)
        results["strong_joint_unwhitened"].append((spec.regime_id, score_batch(X, mask, R_jnt)))

        # blind_whitened_raw
        R_wr = _project_dct(solve_blind_joint_whitened(x, mask, witness, do_wiener=False), synth, dec, mask)
        results["blind_whitened_raw"].append((spec.regime_id, score_batch(X, mask, R_wr)))

        # blind_whitened_wiener
        R_ww = _project_dct(solve_blind_joint_whitened(x, mask, witness, do_wiener=True), synth, dec, mask)
        results["blind_whitened_wiener"].append((spec.regime_id, score_batch(X, mask, R_ww)))

    print(f"Finished B={B} across 12 regimes in {time.time() - t0:.1f}s\n")
    for m in methods:
        rows = results[m]
        pooled = {k: float(np.mean([r[1][k] for r in rows])) for k in LIMITS_POOLED}
        max_reg = {k: float(np.max([r[1][k] for r in rows])) for k in LIMITS_REGIME}
        rev = sum(r[1]["reversals"] for r in rows)
        pairs = sum(r[1]["pairs"] for r in rows)
        p_ok = all(pooled[k] <= LIMITS_POOLED[k] for k in LIMITS_POOLED)
        r_ok = all(max_reg[k] <= LIMITS_REGIME[k] for k in LIMITS_REGIME)
        print(f"=== {m} (pooled_ok={p_ok}, reg_ok={r_ok}, rev={rev}/{pairs}) ===")
        print("  POOLED :", " ".join(f"{k}={pooled[k]:.5f}/{LIMITS_POOLED[k]:.5f}" for k in LIMITS_POOLED))
        print("  MAX_REG:", " ".join(f"{k}={max_reg[k]:.5f}/{LIMITS_REGIME[k]:.5f}" for k in LIMITS_REGIME))
        if m in ("genie_raw", "blind_whitened_raw", "blind_whitened_wiener"):
            for rid, sc in rows:
                flags = [k for k in LIMITS_REGIME if sc[k] > LIMITS_REGIME[k]]
                print(
                    f"    {rid}: N={sc['neural']:.5f} C={sc['chin']:.5f} F={sc['flow']:.5f} "
                    f"S={sc['shape']:.4f} Ct={sc['contrast']:.4f} rev={sc['reversals']}/{sc['pairs']} {flags}"
                )
        print()


if __name__ == "__main__":
    main()

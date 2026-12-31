"""Quick check of zero-phase whitening on our 12 regimes to verify fair >=15% headroom."""
import sys, time, math
import numpy as np
import torch
from scipy.linalg import solveh_banded

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/bcontrols")

from model.PSG_Decoder import PSG_Decoder, synthesis
from hidden_generator import REGIMES, generate_regime_batch, MIN_LAG, NUM_LAGS, EPOCH_LEN
from calibrate_blind import (
    LIMITS_POOLED, LIMITS_REGIME, score_batch, _lag_matrix_np, _project_dct, _dct300_matrix, _fit_ar_whiten
)


def _apply_ar_zero_phase_full(sig: np.ndarray, filt: np.ndarray, M_c: np.ndarray) -> np.ndarray:
    """Apply symmetric (forward + backward average) AR whitening inside each observed patch, preserving edge samples."""
    order = len(filt) - 1
    out = np.zeros_like(sig)
    for p in range(10):
        s0, s1 = p * 300, (p + 1) * 300
        if M_c[s0] < 0.5:
            continue
        seg = sig[s0:s1]
        # Reflect-pad by `order` on both sides so edges aren't zeroed out!
        # Apply causal and anti-causal AR(order) and average -> zero phase shift at contact steps!
        pad_f = np.pad(seg, (order, 0), mode="reflect")
        yf = np.convolve(pad_f, filt, mode="valid")
        pad_b = np.pad(seg[::-1], (order, 0), mode="reflect")
        yb = np.convolve(pad_b, filt, mode="valid")[::-1]
        out[s0:s1] = 0.5 * (yf + yb)
    return out


def solve_blind_zerophase(x: torch.Tensor, mask: torch.Tensor, witness: torch.Tensor) -> torch.Tensor:
    C300 = _dct300_matrix()
    x_np = x.numpy().astype(np.float64)
    m_np = mask.numpy().astype(np.float64)
    w_np = witness.numpy().astype(np.float64)
    out = np.zeros_like(x_np)
    n = EPOCH_LEN

    f_k = np.arange(300, dtype=np.float64) / 6.0
    prior_psd = np.ones((5, 300), dtype=np.float64)
    prior_psd[0] = np.where(f_k < 32.0, 1.0, 0.008)
    prior_psd[1] = np.where(f_k < 32.0, 1.0, 0.008)
    prior_psd[2] = np.where(f_k < 5.0, 2.0, np.where(f_k < 32.0, 0.25, 0.008))
    prior_psd[3] = np.where((f_k >= 14.0) & (f_k <= 38.5), 1.0, 0.008)
    prior_psd[4] = np.where(f_k < 4.5, 3.0, 0.004)

    for r in range(x_np.shape[0]):
        W = _lag_matrix_np(w_np[r])
        Y = x_np[r]
        M = m_np[r]
        obs_patches = [np.where(M[c, ::300] > 0.5)[0] for c in range(5)]
        Y_dct = [Y[c].reshape(10, 300) @ C300 for c in range(5)]
        W_p = W.reshape(10, 300, NUM_LAGS)
        W_dct = np.matmul(C300.T[None, :, :], W_p)

        H_ch = np.zeros((5, NUM_LAGS), dtype=np.float64)
        for c in range(5):
            ps = obs_patches[c]
            inv_s = 1.0 / prior_psd[c]
            Wp = W_dct[ps].reshape(-1, NUM_LAGS)
            Yp = Y_dct[c][ps].reshape(-1)
            wf = np.broadcast_to(inv_s[None, :], (len(ps), 300)).reshape(-1)
            A = (Wp * wf[:, None]).T @ Wp + 1e-3 * np.eye(NUM_LAGS)
            b = (Wp * wf[:, None]).T @ Yp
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

            gu_cur = g * u
            res = (Y - beta[:, None] * gu_cur[None, :]) * M

            ar_filts, ar_ivars = [], []
            for c in range(5):
                ps = obs_patches[c]
                res_p = res[c].reshape(10, 300)[ps]
                filt, ivar = _fit_ar_whiten(res_p, order=6)
                ar_filts.append(filt)
                ar_ivars.append(ivar)
                rdct = res_p @ C300
                emp = np.mean(rdct * rdct, axis=0)
                emp_s = np.convolve(emp, np.array([0.15, 0.2, 0.3, 0.2, 0.15]), mode="same")
                psd[c] = np.maximum(emp_s, 1e-4)

            bu2 = np.zeros(n, dtype=np.float64)
            buy = np.zeros(n, dtype=np.float64)
            for c in range(5):
                if abs(beta[c]) < 1e-6:
                    continue
                wf = ar_filts[c]
                prec = 1.0 / ar_ivars[c]
                Yw = _apply_ar_zero_phase_full(Y[c], wf, M[c])
                uw = _apply_ar_zero_phase_full(u, wf, M[c])
                b_u = beta[c] * uw
                bu2 += prec * (b_u * b_u)
                buy += prec * (b_u * Yw)

            # Adaptive Huber-TV smoothing scaled to median precision-weighted signal energy
            med_bu2 = float(np.median(bu2)) + 1.0
            lam_base = 35.0 * med_bu2
            delta = 0.012
            edge_w = np.full(n - 1, lam_base, dtype=np.float64)
            for _ in range(5):
                diag = bu2 + 1e-4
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

            # Exact DCT-GLS update for h (12,)
            gW_p = (g[:, None] * W).reshape(10, 300, NUM_LAGS)
            gW_dct = np.matmul(C300.T[None, :, :], gW_p)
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
                wf = np.broadcast_to(inv_s[None, :], (len(ps), 300)).reshape(-1)
                A_h += (bc * bc) * ((Gp * wf[:, None]).T @ Gp)
                b_h += bc * ((Gp * wf[:, None]).T @ Yp)
            h = np.linalg.solve(A_h, b_h)
            u = W @ h
            u_rms = math.sqrt(float(np.mean(u * u))) + 1e-12
            h /= u_rms
            u /= u_rms

            # Exact DCT-GLS update for beta_c (5,)
            gu = g * u
            gu_dct = gu.reshape(10, 300) @ C300
            for c in range(5):
                ps = obs_patches[c]
                inv_s = 1.0 / psd[c]
                gp = gu_dct[ps]
                yp = Y_dct[c][ps]
                beta[c] = float(np.sum((gp * yp) * inv_s[None, :])) / (float(np.sum((gp * gp) * inv_s[None, :])) + 1e-8)

        gu = g * (W @ h)
        out[r] = (Y - beta[:, None] * gu[None, :]) * M

    return torch.from_numpy(out.astype(np.float32))


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    dec = PSG_Decoder().eval()
    synth = synthesis()
    t0 = time.time()
    rows = []
    for spec in REGIMES:
        batch = generate_regime_batch(spec, batch_size=B)
        X, x, mask, witness = batch["X"], batch["x"], batch["mask"], batch["witness"]
        R = _project_dct(solve_blind_zerophase(x, mask, witness), synth, dec, mask)
        rows.append((spec.regime_id, score_batch(X, mask, R)))
    pooled = {k: float(np.mean([r[1][k] for r in rows])) for k in LIMITS_POOLED}
    max_reg = {k: float(np.max([r[1][k] for r in rows])) for k in LIMITS_REGIME}
    rev = sum(r[1]["reversals"] for r in rows)
    pairs = sum(r[1]["pairs"] for r in rows)
    p_ok = all(pooled[k] <= LIMITS_POOLED[k] for k in LIMITS_POOLED)
    r_ok = all(max_reg[k] <= LIMITS_REGIME[k] for k in LIMITS_REGIME)
    print(f"Finished B={B} in {time.time()-t0:.1f}s | pooled_ok={p_ok} reg_ok={r_ok} rev={rev}/{pairs}")
    print("  POOLED :", " ".join(f"{k}={pooled[k]:.5f}/{LIMITS_POOLED[k]:.5f} ({100*(1-pooled[k]/LIMITS_POOLED[k]):.1f}%)" for k in LIMITS_POOLED))
    print("  MAX_REG:", " ".join(f"{k}={max_reg[k]:.5f}/{LIMITS_REGIME[k]:.5f} ({100*(1-max_reg[k]/LIMITS_REGIME[k]):.1f}%)" for k in LIMITS_REGIME))
    for rid, sc in rows:
        flags = [k for k in LIMITS_REGIME if sc[k] > LIMITS_REGIME[k]]
        print(f"    {rid}: N={sc['neural']:.5f} C={sc['chin']:.5f} F={sc['flow']:.5f} S={sc['shape']:.4f} Ct={sc['contrast']:.4f} rev={sc['reversals']}/{sc['pairs']} {flags}")


if __name__ == "__main__":
    main()

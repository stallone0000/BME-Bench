"""Verify fair >=15% headroom on our 12 independent regimes using a clean exact-whitened joint solver."""
import sys, time, math
import numpy as np
import torch
from scipy.linalg import solveh_banded

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/bcontrols")

from model.PSG_Decoder import PSG_Decoder, synthesis
from hidden_generator import REGIMES, generate_regime_batch, NUM_LAGS, EPOCH_LEN
from calibrate_blind import (
    LIMITS_POOLED, LIMITS_REGIME, score_batch, _lag_matrix_np, _project_dct, _dct300_matrix
)


def _solve_g_exact_dct(Y_dct, u, beta, M, psd, C300, g_init, n_irls=5):
    """Update g(t) by exact precision-weighted time-domain + DCT-whitened normal equations with D1+D2 Huber-TV."""
    # Exact whitening inside each observed patch p:
    # W_c = C300 @ diag(1/sqrt(psd[c])) @ C300.T is a symmetric positive-definite (300, 300) whitening operator!
    # Wait: if we approximate locally in time: use the exact inverse-PSD filtered residual!
    # Even simpler and exact: for each patch p, form the (300,) whitened projection!
    # Note: for g(t) = g_init(t) + delta_g(t), the residual is:
    #   r_c = Y_c - beta_c * g_init * u   (on observed patches)
    #   d_c = beta_c * u * delta_g
    # In DCT domain: <W_c^{-1} (r_c - d_c), r_c - d_c>
    # Exact gradient w.r.t. g(t): - sum_c beta_c * u_t * [C300 @ (inv_psd_c * C300.T @ r_{c,p})]_t !
    # And diagonal/local Hessian approximation: sum_c beta_c^2 * mean_hf_prec_c * u_t^2 (or exact CG in 6 steps)!
    n = EPOCH_LEN
    obs_p = [np.where(M[c, ::300] > 0.5)[0] for c in range(5)]

    # Precompute u per patch
    u_p = u.reshape(10, 300)

    # Diagonal Hessian proxy using exact whitened u_p!
    # Note: if g(t) is smooth, W_c (g * u) ~ g * (W_c u), and the exact gradient uses ZERO approximation!
    inv_psd = 1.0 / psd  # (5, 300)
    # Effective precision on u_p: exact diagonal of diag(u) C diag(inv_psd) C^T diag(u)
    # For any symmetric PSD matrix Q = C diag(inv_psd) C^T, its diagonal is (C^2) @ inv_psd!
    C2 = C300 * C300  # (300, 300)
    Q_diag = C2 @ inv_psd.T  # (300, 5)
    H_diag = np.zeros(n, dtype=np.float64)
    for c in range(5):
        bc2 = beta[c] * beta[c]
        if bc2 < 1e-12:
            continue
        for p in obs_p[c]:
            H_diag[p * 300 : (p + 1) * 300] += bc2 * Q_diag[:, c] * (u_p[p] ** 2)

    # Exact linear operator A(g) = sum_{c,p} beta_c^2 * u_p * (C diag(inv_psd_c) C^T (u_p * g_p))
    # Exact RHS b = sum_{c,p} beta_c * u_p * (C diag(inv_psd_c) C^T Y_{c,p})
    rhs = np.zeros(n, dtype=np.float64)
    for c in range(5):
        bc = beta[c]
        if abs(bc) < 1e-8:
            continue
        inv_s = inv_psd[c]
        for p in obs_p[c]:
            # Y_dct[c][p] is C300.T @ Y_{c,p}
            wy = C300 @ (inv_s * Y_dct[c][p])
            rhs[p * 300 : (p + 1) * 300] += bc * u_p[p] * wy

    # Vectorized exact matvec over all 5 channels x 10 patches simultaneously!
    # mask_cp: (5, 10) binary
    mask_cp = (M[:, ::300] > 0.5).astype(np.float64)
    w_cp = (beta * beta)[:, None] * mask_cp  # (5, 10)
    # Precompute weighted inv_psd: (5, 10, 300)
    # Actually just (5, 300) * mask_cp
    eff_inv = w_cp.T @ inv_psd  # (10, 300) hoisted!
    def matvec_data(gv):
        gp = gv.reshape(10, 300)  # (10, 300)
        ug = u_p * gp  # (10, 300)
        ug_dct = ug @ C300  # (10, 300)
        w_ug = (ug_dct * eff_inv) @ C300.T  # (10, 300)
        return (u_p * w_ug).reshape(n)

    # Preconditioned CG with banded Huber-TV + D2 smoothness preconditioner!
    # Solve (A_data + D1^T W_huber D1 + lam2 D2^T D2) g = rhs
    g = g_init.copy()
    scale = float(np.median(H_diag)) + 1.0
    lam1 = 15.0 * scale
    lam2 = 400.0 * scale
    delta = 0.015

    for irls in range(n_irls):
        dg = np.abs(np.diff(g))
        # Huber-TV edge weight on D1 and gated D2 (drop D2 across sharp steps!)
        w1 = lam1 / np.sqrt(1.0 + (dg / delta) ** 2)
        d2g = np.abs(np.diff(g, n=2))
        w2 = lam2 / (1.0 + (d2g / 0.008) ** 2)

        # Build pentadiagonal preconditioner P = diag(H_diag) + D1^T diag(w1) D1 + D2^T diag(w2) D2
        # Upper banded format (3, n): row 0 = 2nd superdiag, row 1 = 1st superdiag, row 2 = main diag
        d0 = H_diag.copy() + 1e-4
        d1 = np.zeros(n - 1, dtype=np.float64)
        d2 = np.zeros(n - 2, dtype=np.float64)

        # Add D1^T diag(w1) D1
        d0[:-1] += w1
        d0[1:] += w1
        d1 -= w1

        # Add D2^T diag(w2) D2: (g[i] - 2 g[i+1] + g[i+2])^2
        d0[:-2] += w2
        d0[1:-1] += 4.0 * w2
        d0[2:] += w2
        d1[:-1] -= 2.0 * w2
        d1[1:] -= 2.0 * w2
        d2 += w2

        def matvec_reg(gv):
            out = np.zeros(n, dtype=np.float64)
            # D1^T w1 D1 g
            t1 = w1 * np.diff(gv)
            out[:-1] -= t1
            out[1:] += t1
            # D2^T w2 D2 g
            t2 = w2 * np.diff(gv, n=2)
            out[:-2] += t2
            out[1:-1] -= 2.0 * t2
            out[2:] += t2
            return out

        ab = np.zeros((3, n), dtype=np.float64)
        ab[0, 2:] = d2
        ab[1, 1:] = d1
        ab[2, :] = d0

        # Factorize/solve via banded Cholesky using scipy.linalg.cholesky_banded + cho_solve_banded!
        from scipy.linalg import cholesky_banded, cho_solve_banded
        c_fac = cholesky_banded(ab, lower=False, overwrite_ab=False, check_finite=False)

        # 8 iterations of Preconditioned Conjugate Gradient on exact normal equations!
        r = rhs - (matvec_data(g) + matvec_reg(g))
        z = cho_solve_banded((c_fac, False), r, check_finite=False)
        p_cg = z.copy()
        rz = float(np.dot(r, z))
        for _ in range(5):
            if rz < 1e-12:
                break
            Ap = matvec_data(p_cg) + matvec_reg(p_cg)
            alpha = rz / (float(np.dot(p_cg, Ap)) + 1e-18)
            g = g + alpha * p_cg
            r = r - alpha * Ap
            z = cho_solve_banded((c_fac, False), r, check_finite=False)
            rz_new = float(np.dot(r, z))
            p_cg = z + (rz_new / (rz + 1e-18)) * p_cg
            rz = rz_new

    return g


def solve_blind_exact_gls(x: torch.Tensor, mask: torch.Tensor, witness: torch.Tensor) -> torch.Tensor:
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

        # Bootstrap per-channel FIR via prior quiet-band DCT-GLS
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

        for it in range(4):
            u = W @ h
            u_rms = math.sqrt(float(np.mean(u * u))) + 1e-12
            h /= u_rms
            u /= u_rms
            beta *= u_rms

            # Update empirical PSD from current residual
            gu_cur = g * u
            res = (Y - beta[:, None] * gu_cur[None, :]) * M
            if it > 0:
                for c in range(5):
                    ps = obs_patches[c]
                    rdct = res[c].reshape(10, 300)[ps] @ C300
                    emp = np.mean(rdct * rdct, axis=0)
                    emp_s = np.convolve(emp, np.array([0.15, 0.2, 0.3, 0.2, 0.15]), mode="same")
                    # Floor using median of high-freq tail (245..295) so noise floor isn't underestimated
                    hf = float(np.median(emp[245:295]))
                    psd[c] = np.maximum(emp_s, max(0.5 * hf, 5e-4))

            # Step 1: Exact DCT-GLS PCG update for g(t) (ZERO commutation error, ZERO edge loss!)
            g = _solve_g_exact_dct(Y_dct, u, beta, M, psd, C300, g, n_irls=3)
            g = np.clip(g, 0.10, 4.0)
            g_mean = float(np.mean(g))
            if g_mean > 1e-6:
                g /= g_mean
                beta *= g_mean

            # Step 2: Exact DCT-GLS update for h (12,)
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

            # Step 3: Exact DCT-GLS update for beta_c (5,)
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
        R = _project_dct(solve_blind_exact_gls(x, mask, witness), synth, dec, mask)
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

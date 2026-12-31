import math
import numpy as np
from calibrate_12regimes import (
    REGIME_SPECS, generate_stream, estimate_noise_and_subspace, FS
)


def diag_subspace_fixed():
    for r_idx in [0, 5, 6, 7, 8, 10]:
        spec = REGIME_SPECS[r_idx]
        rng = np.random.default_rng(202600 + r_idx * 997)
        stream = generate_stream(rng, spec)
        err_exact_A = []
        err_blind_a = []
        err_blind_v = []
        for pr in stream:
            X = pr["X_cal"].reshape(300, 30)
            a_true = pr["a"]
            sig2, _ = estimate_noise_and_subspace(X, rank=5, n_iter=8)
            inv_s = 1.0 / np.sqrt(sig2)
            s_hat = np.sqrt(sig2)
            Xw = X * inv_s[None, :]
            U, S, Vt = np.linalg.svd(Xw, full_matrices=False)
            # Active rank k <= 5
            evals = (S ** 2) / 300.0
            k = max(2, min(5, int(np.sum(evals > 1.35))))
            Z = U[:, :k] * math.sqrt(300.0)  # (300, k), Z^T Z / 300 = I
            # Denoised loading matrix A: X_hat = Z @ A.T  => A = diag(s_hat) @ V_k @ diag(S_k / sqrt(300))
            #Wait: subtract noise variance 1 from S_k^2/300 for exact signal loading!
            sig_s = np.sqrt(np.maximum(evals[:k] - 1.0, 1e-6))
            A = (s_hat[:, None] * Vt[:k].T) * sig_s[None, :]  # (30, k)

            # Check exact oracle d_p in span(A)
            d_or = np.linalg.lstsq(A, a_true, rcond=None)[0]
            err_exact_A.append(np.linalg.norm(A @ d_or - a_true) / np.linalg.norm(a_true))

            # BLIND RECOVERY OF d_p (and a_hat) inside span(A)!
            # Step 1: Any pulse vector a = A @ d has:
            #   (i) A[24:30] @ d = 0 (zero reference)
            #   (ii) Z @ d has narrowband energy at some HR f in [40..160] bpm, ZERO slow energy (<0.5 Hz)
            #   (iii) A[:24] @ d >= 0 with green-dominant skin RGB
            # Compute FFT of Z (with Hanning window)
            Zw = Z * np.hanning(300)[:, None]
            Zf = np.fft.rfft(Zw, axis=0)
            freqs = np.fft.rfftfreq(300, d=1.0 / FS)
            # Out-of-band (slow) covariance in Z-space: pulse has ZERO energy below 0.55 Hz!
            slow_mask = (freqs > 0.01) & (freqs < 0.55)
            M_slow = np.real(Zf[slow_mask].conj().T @ Zf[slow_mask])
            M_slow /= (np.trace(M_slow) + 1e-12)
            # Reference covariance in d-space (whitened by reference noise!)
            A_ref_w = A[24:30, :] * inv_s[24:30, None]
            M_ref = A_ref_w.T @ A_ref_w
            M_ref /= (np.trace(M_ref) + 1e-12)

            # Also: skin spatial-color prior! In the 24 skin channels, a is nonnegative and smooth/positive across patches
            # Wait: let's scan HR bins with GEVD: maximize local HR power / (reference + slow + ridge)!
            # Even better: pulse d_p maximizes local HR power while having ZERO ref AND ZERO slow AND positive skin!
            # Penalty matrix in d-space:
            # Notice Z_hr = Zf[f] @ d has magnitude |Zf[f] @ d|^2, while M_ref penalizes reference energy of A@d!
            # Wait: check exact units! If d is unit-norm (||d||=1, so sd(Z@d)=1):
            #   ||A_ref_w @ d||^2 = 0 for true pulse d_p!
            #   d^T M_slow d ~ 0 for true pulse d_p!
            #   For any illumination source, ||A_ref_w @ d||^2 is HUGE!
            #   For any motion source, d^T M_slow d is LARGE (or bursts -> high kurtosis, AND A[:24]@d is SIGNED!).
            # Solve GEVD at each HR bin f in [40..160] bpm:
            #   max d^T M_f d / d^T (20 * M_ref + 5 * M_slow + 0.02 * I) d
            Pen = 25.0 * M_ref + 4.0 * M_slow + 0.02 * np.eye(k)
            L_pen = np.linalg.cholesky(Pen)
            Linv = np.linalg.inv(L_pen)

            hr_indices = np.where((freqs >= 40.0 / 60.0) & (freqs <= 160.0 / 60.0))[0]
            best_sc = -1e9
            best_d = None
            for idx_f in hr_indices:
                lo = max(0, idx_f - 1)
                hi = min(len(freqs), idx_f + 2)
                sub = Zf[lo:hi]
                Mf = np.real(sub.conj().T @ sub)
                # Also add 2nd harmonic bin (weighted 0.2)
                idx_2f = min(len(freqs) - 1, idx_f * 2)
                sub2 = Zf[max(0, idx_2f - 1) : min(len(freqs), idx_2f + 2)]
                Mf = Mf + 0.15 * np.real(sub2.conj().T @ sub2)

                evg, ecg = np.linalg.eigh(Linv @ Mf @ Linv.T)
                for m_idx in (-1, -2) if k >= 2 else (-1,):
                    d = Linv.T @ ecg[:, m_idx]
                    d /= (np.linalg.norm(d) + 1e-12)
                    cand = (A @ d).reshape(10, 3)
                    if np.mean(cand[:8, 1]) < 0:
                        d = -d
                        cand = -cand
                    skin = cand[:8]
                    n_all = np.linalg.norm(cand) + 1e-12
                    ref_f = np.linalg.norm(cand[8:]) / n_all
                    neg_f = np.linalg.norm(np.minimum(skin, 0.0)) / (np.linalg.norm(skin) + 1e-12)
                    mrgb = np.mean(skin, axis=0)
                    prior = np.array([0.40, 1.0, 0.26])
                    prior /= np.linalg.norm(prior)
                    rcos = float(np.dot(mrgb, prior) / (np.linalg.norm(mrgb) + 1e-12))
                    # Wave properties
                    w_t = Z @ d
                    wf = np.abs(np.fft.rfft(w_t * np.hanning(300))) ** 2
                    tot_w = np.sum(wf) + 1e-12
                    in_f = np.sum(wf[lo:hi]) / tot_w
                    in_2f = np.sum(wf[max(0, idx_2f - 1) : min(len(freqs), idx_2f + 2)]) / tot_w
                    slow_w = np.sum(wf[slow_mask]) / tot_w
                    # Kurtosis (sinusoid ~ 1.5-2.3, burst > 4.5)
                    kurt = float(np.mean((w_t / (np.std(w_t) + 1e-12)) ** 4))
                    k_pen = max(0.0, kurt - 3.2) * 0.4
                    sc = (
                        3.5 * rcos
                        - 8.0 * ref_f
                        - 7.0 * neg_f
                        + 3.0 * (in_f + 0.5 * in_2f)
                        - 3.5 * slow_w
                        - k_pen
                    )
                    if sc > best_sc:
                        best_sc = sc
                        best_d = d.copy()

            # Refine best_d! Notice in Z-space, we can now project OUT the orthogonal (k-1) disturbance directions?
            # Wait: A @ best_d is our estimated a_hat!
            a_hat = (A @ best_d).reshape(10, 3)
            a_hat[8:] = 0.0
            a_hat = np.maximum(a_hat, 0.0)
            a_hat /= max(np.mean(a_hat[:8, 1]), 1e-6)
            err_blind_a.append(np.linalg.norm(a_hat.ravel() - a_true) / np.linalg.norm(a_true))

            # Check gain error of MVDR beamformer using a_hat and orthogonal (k-1) subspace in A!
            # Wait: the orthogonal complement of best_d in R^k gives the (k-1) disturbance waves S_other = Z @ D_orth,
            # and their spatial columns are A @ D_orth!
            Q_d, _ = np.linalg.qr(np.column_stack([best_d, np.eye(k)]))
            D_orth = Q_d[:, 1:k]
            U_int = A @ D_orth
            R = np.diag(sig2) + 40.0 * (U_int @ U_int.T) + 1e-6 * np.eye(30)
            Ra = np.linalg.solve(R, a_hat.ravel())
            v = Ra / np.dot(a_hat.ravel(), Ra)
            err_blind_v.append(abs(float(np.dot(a_true, v)) - 1.0))

        print(
            f"{spec['name']:22s} | oracle_A_err={np.mean(err_exact_A):.4f} | "
            f"blind_a_err={np.mean(err_blind_a):.4f} (med={np.median(err_blind_a):.4f}) | "
            f"clip_gain_err={np.mean(err_blind_v):.4f}"
        )


if __name__ == "__main__":
    diag_subspace_fixed()

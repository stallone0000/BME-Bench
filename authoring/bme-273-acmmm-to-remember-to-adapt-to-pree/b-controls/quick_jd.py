import math
import time
import numpy as np
import torch
from calibrate_12regimes import (
    REGIME_SPECS, POOLED_CEILINGS, REGIME_CEILINGS,
    generate_stream, gls_beamformer, invert_tta, RefTrainer,
    single_psd_hr, sd, estimate_noise_and_subspace,
    N_FRAMES, FS
)


def jacobi_joint_diag_fast(M_arr, max_sweeps=30, tol=1e-6):
    """Exact Cardoso-Souloumiac real orthogonal JD on array M_arr of shape (m, k, k)."""
    m, k, _ = M_arr.shape
    M = M_arr.copy()
    Q = np.eye(k)
    for _ in range(max_sweeps):
        max_s = 0.0
        for p in range(k):
            for q in range(p + 1, k):
                h1 = M[:, p, p] - M[:, q, q]
                h2 = M[:, p, q] + M[:, q, p]
                g11 = float(np.dot(h1, h1))
                g12 = float(np.dot(h1, h2))
                g22 = float(np.dot(h2, h2))
                # Principal eigenvector of [[g11, g12], [g12, g22]] is (cos 2t, sin 2t)
                # Angle of principal eigenvector is phi = 0.5 * atan2(2*g12, g11 - g22) = 2*theta!
                # Wait: check sign! If (cos 2t, sin 2t) maximizes (cos2t * h1 + sin2t * h2)^2:
                # 2*theta = 0.5 * atan2(2*g12, g11 - g22)  =>  theta = 0.25 * atan2(2*g12, g11 - g22)
                # Check: if M = diag(1, 0) rotated by alpha: M_pp - M_qq = cos(2a), 2*M_pq = sin(2a)
                # Then g11 = cos^2(2a), g22 = sin^2(2a), g12 = cos(2a)sin(2a)
                # 2*g12 = sin(4a), g11 - g22 = cos(4a) => atan2(2*g12, g11-g22) = 4a => theta = a!
                theta = 0.25 * math.atan2(2.0 * g12, g11 - g22)
                c = math.cos(theta)
                s = math.sin(theta)
                if abs(s) > 1e-7:
                    max_s = max(max_s, abs(s))
                    mp = M[:, p, :].copy()
                    mq = M[:, q, :].copy()
                    M[:, p, :] = c * mp + s * mq
                    M[:, q, :] = -s * mp + c * mq
                    mp = M[:, :, p].copy()
                    mq = M[:, :, q].copy()
                    M[:, :, p] = c * mp + s * mq
                    M[:, :, q] = -s * mp + c * mq
                    qp = Q[:, p].copy()
                    qq = Q[:, q].copy()
                    Q[:, p] = c * qp + s * qq
                    Q[:, q] = -s * qp + c * qq
        if max_s < tol:
            break
    return Q


def quick_test():
    torch.set_num_threads(1)
    # Unit test JD on exact synthetic rotated diagonal matrices
    rng = np.random.default_rng(0)
    Q0, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    Ms = np.array([Q0 @ np.diag(rng.uniform(0.1, 3.0, 5)) @ Q0.T for _ in range(10)])
    Q_est = jacobi_joint_diag_fast(Ms)
    P = np.abs(Q0.T @ Q_est)
    print("JD unit test max off-perm:", float(np.max(P - np.diag(np.diag(P[np.argmax(P, axis=1)]))) if False else np.min(np.max(P, axis=0))))

    # Test clip extraction on R01 and R06
    for r_idx in [0, 5, 6, 7]:
        spec = REGIME_SPECS[r_idx]
        rng = np.random.default_rng(202600 + r_idx * 997)
        stream = generate_stream(rng, spec)
        a_errs = []
        sub_errs = []
        for pr in stream:
            X = pr["X_cal"].reshape(300, 30)
            sig2, _ = estimate_noise_and_subspace(X, rank=5, n_iter=8)
            inv_s = 1.0 / np.sqrt(sig2)
            Xw = X * inv_s[None, :]
            U, S, Vt = np.linalg.svd(Xw, full_matrices=False)
            k = 5
            Z = U[:, :k] * math.sqrt(300.0)
            Zf = np.fft.rfft(Z * np.hanning(300)[:, None], axis=0)
            freqs = np.fft.rfftfreq(300, d=1.0 / FS)
            Ms_list = []
            for lo, hi in [(0.05, 0.25), (0.25, 0.55), (0.6, 0.85), (0.85, 1.1), (1.1, 1.35), (1.35, 1.6),
                           (1.6, 1.85), (1.85, 2.1), (2.1, 2.4), (2.4, 2.75), (2.75, 3.2), (3.2, 5.0), (5.0, 9.0)]:
                mask = (freqs >= lo) & (freqs < hi)
                if np.any(mask):
                    sub = Zf[mask]
                    M = np.real(sub.conj().T @ sub)
                    tr = np.trace(M)
                    if tr > 1e-12:
                        Ms_list.append(M / tr)
            for w_idx in range(5):
                seg = Z[w_idx * 60 : (w_idx + 1) * 60]
                M = (seg.T @ seg) / 60.0
                Ms_list.append(M / (np.trace(M) + 1e-12))
            for lag in (1, 2, 4, 8, 15):
                Cl = (Z[:-lag].T @ Z[lag:]) / (300 - lag)
                Ms_list.append(0.5 * (Cl + Cl.T))
            Q = jacobi_joint_diag_fast(np.array(Ms_list))
            S_sep = Z @ Q
            A_orig = ((Vt[:k].T * (S[:k] / math.sqrt(300.0))[None, :]) @ Q) * np.sqrt(sig2)[:, None]
            # Check best cosine match to true a among the k columns!
            a_true = pr["a"]
            cos_best = max(abs(np.dot(A_orig[:, i], a_true)) / (np.linalg.norm(A_orig[:, i]) * np.linalg.norm(a_true)) for i in range(k))
            # Normalize matched column
            best_i = int(np.argmax([abs(np.dot(A_orig[:, i], a_true)) / (np.linalg.norm(A_orig[:, i]) * np.linalg.norm(a_true)) for i in range(k)]))
            col = A_orig[:, best_i].reshape(10, 3)
            if np.mean(col[:8, 1]) < 0:
                col = -col
            col[8:] = 0
            col = np.maximum(col, 0)
            col /= np.mean(col[:8, 1])
            a_errs.append(np.linalg.norm(col.ravel() - a_true) / np.linalg.norm(a_true))
            sub_errs.append(1.0 - cos_best)
        print(f"{spec['name']:22s} | mean rel_err(a)={np.mean(a_errs):.4f} max={np.max(a_errs):.4f} | mean(1-cos)={np.mean(sub_errs):.5f}")


if __name__ == "__main__":
    quick_test()

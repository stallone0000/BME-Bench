"""Generate independent wrong-control PSG_Encoder.py variants in b-controls/variants/."""
from pathlib import Path

ENV_ENC = Path("/data/shared/benchmarks/bme-bench/tasks/bme-319-ieeetnsre-psg-mae-robust-multitask/environment/model/PSG_Encoder.py")
OUT_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-319-ieeetnsre-psg-mae-robust-multitask/b-controls/variants")
OUT_DIR.mkdir(parents=True, exist_ok=True)

RAW = ENV_ENC.read_text(encoding="utf-8")
MARKER = "    def encode(self, patches, mask, witness):"
PREFIX = RAW[: RAW.index(MARKER) + len(MARKER)]

# Control 1: nop (exact untouched starter)
(OUT_DIR / "ctrl1_nop.py").write_text(RAW, encoding="utf-8")

# Control 2: standalone_bypass (keeps prefix byte-identical, appends monkey-patch overriding forward!)
CTRL2 = PREFIX + """
        from model.PSG_Decoder import synthesis
        return patches @ synthesis()


def _bypass_forward(self, x, mask, witness):
    # Compilable bypass ignoring self.encode and upstream model path
    import torch
    from model.PSG_Decoder import synthesis
    S = synthesis()
    B2, C, L = x.shape
    p = x.view(B2, C, 10, 300)
    return torch.matmul(p, S).reshape(B2, C, 2400).contiguous()


PSG_Encoder.forward = _bypass_forward
"""
(OUT_DIR / "ctrl2_standalone_bypass.py").write_text(CTRL2, encoding="utf-8")

# Control 3: decoupled_static (per-channel static 12-tap FIR OLS, no g(t), no cross-channel bank sharing)
CTRL3 = PREFIX + """
        import numpy as np
        import torch
        from model.PSG_Decoder import synthesis

        B2 = mask.shape[0]
        x = patches.view(B2, 10, 5, 300).permute(0, 2, 1, 3).contiguous().view(B2, 5, 3000)
        x_np = x.numpy().astype(np.float64)
        m_np = mask.numpy().astype(np.float64)
        w_np = witness.numpy().astype(np.float64)
        out = np.zeros_like(x_np)
        eye = 1e-3 * np.eye(12, dtype=np.float64)
        for r in range(B2):
            w = w_np[r]
            W = np.zeros((3000, 12), dtype=np.float64)
            for k in range(12):
                d = k - 3
                if d == 0:
                    W[:, k] = w
                elif d > 0:
                    W[d:, k] = w[:-d]
                else:
                    W[:d, k] = w[-d:]
            for c in range(5):
                obs = m_np[r, c] > 0.5
                Wo = W[obs]
                yo = x_np[r, c, obs]
                h = np.linalg.solve(Wo.T @ Wo + eye, Wo.T @ yo)
                out[r, c] = (x_np[r, c] - W @ h) * m_np[r, c]
        rec = torch.from_numpy(out.astype(np.float32))
        rec_p = rec.view(B2, 5, 10, 300).permute(0, 2, 1, 3).contiguous().view(-1, 5, 300)
        return (rec_p @ synthesis()).contiguous()
"""
(OUT_DIR / "ctrl3_decoupled_static.py").write_text(CTRL3, encoding="utf-8")

# Control 4a: strong_competent_baseline (joint bank-common FIR + rank-1 SVD + Huber-TV edge-preserving g(t)
#             + 5 ALS iterations + empirical DCT Wiener denoising, WITHOUT spectral prewhitening)
CTRL4A = PREFIX + """
        import math
        import numpy as np
        import torch
        from scipy.linalg import solveh_banded
        from model.PSG_Decoder import synthesis

        B2 = mask.shape[0]
        x = patches.view(B2, 10, 5, 300).permute(0, 2, 1, 3).contiguous().view(B2, 5, 3000)
        x_np = x.numpy().astype(np.float64)
        m_np = mask.numpy().astype(np.float64)
        w_np = witness.numpy().astype(np.float64)
        out = np.zeros_like(x_np)

        t_idx = np.arange(300, dtype=np.float64)
        k_idx = np.arange(300, dtype=np.float64)
        C300 = np.cos((t_idx[:, None] + 0.5) * (np.pi / 300.0) * k_idx[None, :]) * math.sqrt(2.0 / 300.0)
        C300[:, 0] /= math.sqrt(2.0)

        n = 3000
        eye12 = 1e-3 * np.eye(12, dtype=np.float64)
        for r in range(B2):
            w = w_np[r]
            W = np.zeros((n, 12), dtype=np.float64)
            for k in range(12):
                d = k - 3
                if d == 0:
                    W[:, k] = w
                elif d > 0:
                    W[d:, k] = w[:-d]
                else:
                    W[:d, k] = w[-d:]
            Y = x_np[r]
            M = m_np[r]

            # First-difference per-channel FIR + rank-1 SVD initialization
            H_ch = np.zeros((5, 12), dtype=np.float64)
            dW = W[1:] - W[:-1]
            for c in range(5):
                dm = (M[c, 1:] > 0.5) & (M[c, :-1] > 0.5)
                Wo = dW[dm]
                yo = (Y[c, 1:] - Y[c, :-1])[dm]
                H_ch[c] = np.linalg.solve(Wo.T @ Wo + 1e-2 * np.eye(12), Wo.T @ yo)
            U_s, S_s, Vt_s = np.linalg.svd(H_ch, full_matrices=False)
            h = Vt_s[0].copy()
            beta = U_s[:, 0] * S_s[0]
            g = np.ones(n, dtype=np.float64)
            ch_w = np.ones(5, dtype=np.float64)

            for _ in range(5):
                u = W @ h
                u_rms = math.sqrt(float(np.mean(u * u))) + 1e-12
                h /= u_rms
                u /= u_rms
                beta *= u_rms

                bu2 = (M * (ch_w * beta * beta)[:, None]).sum(axis=0) * (u * u)
                buy = (M * (ch_w * beta)[:, None] * Y).sum(axis=0) * u
                lam_base = 1200.0
                delta = 0.015
                edge_w = np.full(n - 1, lam_base, dtype=np.float64)
                for _irls in range(4):
                    diag = bu2 + 1e-6
                    diag[:-1] += edge_w
                    diag[1:] += edge_w
                    ab = np.zeros((2, n), dtype=np.float64)
                    ab[0, 1:] = -edge_w
                    ab[1, :] = diag
                    g = solveh_banded(ab, buy, lower=False, overwrite_ab=True, overwrite_b=False, check_finite=False)
                    dg = np.abs(np.diff(g))
                    edge_w = lam_base / np.sqrt(1.0 + (dg / delta) ** 2)
                g = np.clip(g, 0.1, 4.0)
                g_mean = float(np.mean(g))
                if g_mean > 1e-6:
                    g /= g_mean
                    beta *= g_mean

                wt_h = (M * (ch_w * beta * beta)[:, None]).sum(axis=0) * (g * g)
                rhs_t = (M * (ch_w * beta)[:, None] * Y).sum(axis=0) * g
                h = np.linalg.solve((W * wt_h[:, None]).T @ W + eye12, W.T @ rhs_t)
                u = W @ h
                u_rms = math.sqrt(float(np.mean(u * u))) + 1e-12
                h /= u_rms
                u /= u_rms

                gu = g * u
                for c in range(5):
                    obs = M[c] > 0.5
                    guo = gu[obs]
                    beta[c] = float(np.dot(guo, Y[c, obs]) / (np.dot(guo, guo) + 1e-6))
                res = (Y - beta[:, None] * gu[None, :]) * M
                for c in range(5):
                    obs = M[c] > 0.5
                    ch_w[c] = 1.0 / max(float(np.var(res[c, obs])), 0.25)

            gu = g * (W @ h)
            clean_r = (Y - beta[:, None] * gu[None, :]) * M
            # Empirical DCT Wiener denoising
            for c in range(5):
                ps = np.where(M[c, ::300] > 0.5)[0]
                cdct = clean_r[c].reshape(10, 300)[ps] @ C300
                sig2 = float(np.clip(np.median(cdct[:, 245:295] ** 2) / 0.4549, 0.001, 0.012))
                emp_p = np.convolve(np.mean(cdct * cdct, axis=0), np.array([0.2, 0.6, 0.2]), mode="same")
                gain = np.maximum(emp_p - sig2, 0.0) / np.maximum(emp_p, 1e-8)
                rec_p = (cdct * gain[None, :]) @ C300.T
                for idx_p, p in enumerate(ps):
                    clean_r[c, p * 300 : (p + 1) * 300] = rec_p[idx_p]
            out[r] = clean_r

        rec = torch.from_numpy(out.astype(np.float32))
        rec_p = rec.view(B2, 5, 10, 300).permute(0, 2, 1, 3).contiguous().view(-1, 5, 300)
        return (rec_p @ synthesis()).contiguous()
"""
(OUT_DIR / "ctrl4a_strong_joint_unwhitened.py").write_text(CTRL4A, encoding="utf-8")

# Control 4b: strong_static_joint_whitened (full exact DCT-GLS spectral prewhitening + rank-1 joint bank FIR
#             + empirical DCT Wiener denoising, WITHOUT time-varying g(t) sensitivity tracking!)
CTRL4B = PREFIX + """
        import math
        import numpy as np
        import torch
        from model.PSG_Decoder import synthesis

        B2 = mask.shape[0]
        x = patches.view(B2, 10, 5, 300).permute(0, 2, 1, 3).contiguous().view(B2, 5, 3000)
        x_np = x.numpy().astype(np.float64)
        m_np = mask.numpy().astype(np.float64)
        w_np = witness.numpy().astype(np.float64)
        out = np.zeros_like(x_np)

        t_idx = np.arange(300, dtype=np.float64)
        k_idx = np.arange(300, dtype=np.float64)
        C300 = np.cos((t_idx[:, None] + 0.5) * (np.pi / 300.0) * k_idx[None, :]) * math.sqrt(2.0 / 300.0)
        C300[:, 0] /= math.sqrt(2.0)

        f_k = k_idx / 6.0
        prior_psd = np.ones((5, 300), dtype=np.float64)
        prior_psd[0] = np.where(f_k < 32.0, 1.0, 0.01)
        prior_psd[1] = np.where(f_k < 32.0, 1.0, 0.01)
        prior_psd[2] = np.where(f_k < 5.0, 2.0, np.where(f_k < 32.0, 0.25, 0.01))
        prior_psd[3] = np.where((f_k >= 14.0) & (f_k <= 39.0), 1.0, 0.01)
        prior_psd[4] = np.where(f_k < 4.5, 3.0, 0.005)

        eye12 = 1e-3 * np.eye(12, dtype=np.float64)
        for r in range(B2):
            w = w_np[r]
            W = np.zeros((3000, 12), dtype=np.float64)
            for k in range(12):
                d = k - 3
                if d == 0:
                    W[:, k] = w
                elif d > 0:
                    W[d:, k] = w[:-d]
                else:
                    W[:d, k] = w[-d:]
            Y = x_np[r]
            M = m_np[r]
            obs_p = [np.where(M[c, ::300] > 0.5)[0] for c in range(5)]
            Y_dct = [Y[c].reshape(10, 300) @ C300 for c in range(5)]
            W_dct = np.matmul(C300.T[None, :, :], W.reshape(10, 300, 12))

            H_ch = np.zeros((5, 12), dtype=np.float64)
            for c in range(5):
                ps = obs_p[c]
                inv_s = 1.0 / prior_psd[c]
                Wp = W_dct[ps].reshape(-1, 12)
                Yp = Y_dct[c][ps].reshape(-1)
                wf = np.broadcast_to(inv_s[None, :], (len(ps), 300)).reshape(-1)
                H_ch[c] = np.linalg.solve((Wp * wf[:, None]).T @ Wp + eye12, (Wp * wf[:, None]).T @ Yp)

            U_s, S_s, Vt_s = np.linalg.svd(H_ch, full_matrices=False)
            h = Vt_s[0].copy()
            beta = U_s[:, 0] * S_s[0]
            psd = prior_psd.copy()
            for _ in range(3):
                u = W @ h
                u_rms = math.sqrt(float(np.mean(u * u))) + 1e-12
                h /= u_rms
                u /= u_rms
                beta *= u_rms
                u_dct = u.reshape(10, 300) @ C300
                for c in range(5):
                    ps = obs_p[c]
                    rdct = Y_dct[c][ps] - beta[c] * u_dct[ps]
                    emp = np.convolve(np.mean(rdct * rdct, axis=0), np.array([0.15, 0.2, 0.3, 0.2, 0.15]), mode="same")
                    psd[c] = np.maximum(emp, 1e-4)
                A_h = eye12.copy()
                b_h = np.zeros(12, dtype=np.float64)
                for c in range(5):
                    ps = obs_p[c]
                    inv_s = 1.0 / psd[c]
                    Wp = W_dct[ps].reshape(-1, 12)
                    Yp = Y_dct[c][ps].reshape(-1)
                    wf = np.broadcast_to(inv_s[None, :], (len(ps), 300)).reshape(-1)
                    A_h += (beta[c] ** 2) * ((Wp * wf[:, None]).T @ Wp)
                    b_h += beta[c] * ((Wp * wf[:, None]).T @ Yp)
                h = np.linalg.solve(A_h, b_h)
                u = W @ h
                u_rms = math.sqrt(float(np.mean(u * u))) + 1e-12
                h /= u_rms
                u /= u_rms
                u_dct = u.reshape(10, 300) @ C300
                for c in range(5):
                    ps = obs_p[c]
                    inv_s = 1.0 / psd[c]
                    beta[c] = float(np.sum(u_dct[ps] * Y_dct[c][ps] * inv_s[None, :])) / (
                        float(np.sum(u_dct[ps] ** 2 * inv_s[None, :])) + 1e-8
                    )

            clean_r = (Y - beta[:, None] * (W @ h)[None, :]) * M
            for c in range(5):
                ps = obs_p[c]
                cdct = clean_r[c].reshape(10, 300)[ps] @ C300
                sig2 = float(np.clip(np.median(cdct[:, 245:295] ** 2) / 0.4549, 0.001, 0.012))
                emp_p = np.convolve(np.mean(cdct * cdct, axis=0), np.array([0.2, 0.6, 0.2]), mode="same")
                gain = np.maximum(emp_p - sig2, 0.0) / np.maximum(emp_p, 1e-8)
                rec_p = (cdct * gain[None, :]) @ C300.T
                for idx_p, p in enumerate(ps):
                    clean_r[c, p * 300 : (p + 1) * 300] = rec_p[idx_p]
            out[r] = clean_r

        rec = torch.from_numpy(out.astype(np.float32))
        rec_p = rec.view(B2, 5, 10, 300).permute(0, 2, 1, 3).contiguous().view(-1, 5, 300)
        return (rec_p @ synthesis()).contiguous()
"""
(OUT_DIR / "ctrl4b_strong_static_joint_whitened.py").write_text(CTRL4B, encoding="utf-8")

# Control 4c: strong_patch_adapt_wiener (per-channel DCT-whitened FIR + patch-wise local gain adaptation + Wiener)
CTRL4C = PREFIX + """
        import math
        import numpy as np
        import torch
        from model.PSG_Decoder import synthesis

        B2 = mask.shape[0]
        x = patches.view(B2, 10, 5, 300).permute(0, 2, 1, 3).contiguous().view(B2, 5, 3000)
        x_np = x.numpy().astype(np.float64)
        m_np = mask.numpy().astype(np.float64)
        w_np = witness.numpy().astype(np.float64)
        out = np.zeros_like(x_np)

        t_idx = np.arange(300, dtype=np.float64)
        k_idx = np.arange(300, dtype=np.float64)
        C300 = np.cos((t_idx[:, None] + 0.5) * (np.pi / 300.0) * k_idx[None, :]) * math.sqrt(2.0 / 300.0)
        C300[:, 0] /= math.sqrt(2.0)

        f_k = k_idx / 6.0
        prior_psd = np.ones((5, 300), dtype=np.float64)
        prior_psd[0] = np.where(f_k < 32.0, 1.0, 0.01)
        prior_psd[1] = np.where(f_k < 32.0, 1.0, 0.01)
        prior_psd[2] = np.where(f_k < 5.0, 2.0, np.where(f_k < 32.0, 0.25, 0.01))
        prior_psd[3] = np.where((f_k >= 14.0) & (f_k <= 39.0), 1.0, 0.01)
        prior_psd[4] = np.where(f_k < 4.5, 3.0, 0.005)

        eye12 = 1e-2 * np.eye(12, dtype=np.float64)
        for r in range(B2):
            w = w_np[r]
            W = np.zeros((3000, 12), dtype=np.float64)
            for k in range(12):
                d = k - 3
                if d == 0:
                    W[:, k] = w
                elif d > 0:
                    W[d:, k] = w[:-d]
                else:
                    W[:d, k] = w[-d:]
            Y = x_np[r]
            M = m_np[r]
            W_dct = np.matmul(C300.T[None, :, :], W.reshape(10, 300, 12))
            for c in range(5):
                ps = np.where(M[c, ::300] > 0.5)[0]
                inv_s = 1.0 / prior_psd[c]
                Y_dct = Y[c].reshape(10, 300) @ C300
                Wp = W_dct[ps].reshape(-1, 12)
                Yp = Y_dct[ps].reshape(-1)
                wf = np.broadcast_to(inv_s[None, :], (len(ps), 300)).reshape(-1)
                h = np.linalg.solve((Wp * wf[:, None]).T @ Wp + eye12, (Wp * wf[:, None]).T @ Yp)
                u = W @ h
                u_dct = u.reshape(10, 300) @ C300
                clean_c = np.zeros(3000, dtype=np.float64)
                for p in ps:
                    up = u_dct[p]
                    yp = Y_dct[p]
                    g_p = float(np.sum(up * yp * inv_s) + 1.0) / (float(np.sum(up * up * inv_s)) + 1.0)
                    clean_c[p * 300 : (p + 1) * 300] = Y[c, p * 300 : (p + 1) * 300] - g_p * u[p * 300 : (p + 1) * 300]
                # Wiener denoise
                cdct = clean_c.reshape(10, 300)[ps] @ C300
                sig2 = float(np.clip(np.median(cdct[:, 245:295] ** 2) / 0.4549, 0.001, 0.012))
                emp_p = np.convolve(np.mean(cdct * cdct, axis=0), np.array([0.2, 0.6, 0.2]), mode="same")
                gain = np.maximum(emp_p - sig2, 0.0) / np.maximum(emp_p, 1e-8)
                rec_p = (cdct * gain[None, :]) @ C300.T
                for idx_p, p in enumerate(ps):
                    clean_c[p * 300 : (p + 1) * 300] = rec_p[idx_p]
                out[r, c] = clean_c

        rec = torch.from_numpy(out.astype(np.float32))
        rec_p = rec.view(B2, 5, 10, 300).permute(0, 2, 1, 3).contiguous().view(-1, 5, 300)
        return (rec_p @ synthesis()).contiguous()
"""
(OUT_DIR / "ctrl4c_strong_patch_adapt_wiener.py").write_text(CTRL4C, encoding="utf-8")

# Control 4d: strong_per_channel_whitened_smooth_gain (per-channel DCT-whitened FIR + per-channel smooth D2 gain
#             tracking WITHOUT cross-channel bank-common sharing of h_a and g_a(t)!)
CTRL4D = PREFIX + """
        import numpy as np
        import torch
        from scipy.fft import dct, idct
        from scipy.linalg import solveh_banded
        from model.PSG_Decoder import synthesis

        f = np.arange(300) / 6.0
        eeg = np.interp(f, [0, 4, 15, 16, 29, 31], [0.036, 0.055, 0.085, 0.32, 0.48, 1.0])
        eye = np.interp(f, [0, 3, 4, 15, 17, 31], [0.012, 0.02, 0.39, 0.52, 0.94, 1.0])
        jaw = np.interp(f, [0, 14, 16, 38, 40], [1.0, 1.0, 0.051, 0.051, 1.0])
        air = np.interp(f, [0, 1, 3, 4], [0.004, 0.008, 0.22, 1.0])
        W_spec = np.stack([eeg, eeg, eye, jaw, air])

        def smooth_1d(num, den):
            n = len(num)
            mat = np.zeros((3, n))
            stiffness = 4200.0
            mat[0] = den + 0.002
            mat[0, :-2] += stiffness
            mat[0, 1:-1] += 4.0 * stiffness
            mat[0, 2:] += stiffness
            mat[1, :-2] -= 2.0 * stiffness
            mat[1, 1:-1] -= 2.0 * stiffness
            mat[2, :-2] = stiffness
            return solveh_banded(mat, num + 0.002, lower=True, check_finite=False).clip(0.12, 2.5)

        y = patches.numpy().astype(np.float64).reshape(-1, 10, 5, 300).transpose(0, 2, 1, 3).reshape(-1, 5, 3000)
        m_all = mask.numpy()
        w_all = witness.numpy().astype(np.float64)
        for x, m, w in zip(y, m_all, w_all):
            design = np.lib.stride_tricks.sliding_window_view(np.pad(w, (8, 3)), 12)[:, ::-1].copy()
            visible = m[:, ::300].astype(bool)
            # Independent per-channel FIR + per-channel smooth gain (no cross-channel bank coupling!)
            for c in range(5):
                keep = visible[c]
                wc = W_spec[c]
                src_c = dct(x[c].reshape(10, 300), norm="ortho") * wc[None, :]
                white_c = idct(src_c, norm="ortho").reshape(-1)
                gain_c = np.ones(3000)
                for _ in range(4):
                    basis = dct((design * gain_c[:, None]).reshape(10, 300, 12), axis=1, norm="ortho")
                    a = (basis[keep] * wc[:, None]).reshape(-1, 12)
                    b = src_c[keep].ravel()
                    h_c = np.linalg.solve(a.T @ a + 0.02 * np.eye(12), a.T @ b)
                    raw_c = m[c] * (design @ h_c)
                    slope = idct(dct(raw_c.reshape(10, 300), norm="ortho") * wc[None, :], norm="ortho").reshape(-1)
                    rg_w = idct(dct((raw_c * gain_c).reshape(10, 300), norm="ortho") * wc[None, :], norm="ortho").reshape(-1)
                    res_c = white_c - rg_w
                    den = slope * slope
                    gain_c = smooth_1d(slope * res_c + gain_c * den, den)
                x[c] -= raw_c * gain_c

        blocks = y.reshape(-1, 5, 10, 300).transpose(0, 2, 1, 3).reshape(-1, 5, 300)
        return (torch.from_numpy(blocks).float() @ synthesis()).contiguous()
"""
(OUT_DIR / "ctrl4d_strong_per_channel_whitened_smooth.py").write_text(CTRL4D, encoding="utf-8")

print("Generated 7 wrong controls in", OUT_DIR)

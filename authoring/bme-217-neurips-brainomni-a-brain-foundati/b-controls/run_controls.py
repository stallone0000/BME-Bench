"""Run Role B independent blind solver + >= 4 wrong controls against frozen /tests/test.sh."""
import json
import os
import shutil
import subprocess
import tempfile

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-217-neurips-brainomni-a-brain-foundati"
ENV_DIR = os.path.join(TASK_DIR, "environment")
TESTS_DIR = os.path.join(TASK_DIR, "tests")
OUT_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-217-neurips-brainomni-a-brain-foundati/b-controls"
IMAGE = "bmebench-b-bme-217-neurips-brainomni-a-brain-foundati:verify"

BEGIN = "    # BEGIN EDIT\n"
END = "    # END EDIT\n"

RECOVER_OPT = '''    def recover(self, p):
        import numpy as np
        from scipy.fft import dct, idct

        x = p['x']
        valid = p['valid']
        kind = p['kind']
        L = p['L']
        tap = p['tap']
        lag = p['lag']
        sigma = p['sigma']
        psd = p['psd']
        C, T = x.shape
        S = L.shape[1]
        n_blocks = T // 16
        s_psd = np.sqrt(np.maximum(psd, 0.0))
        sig2 = sigma ** 2
        blk_v = valid.reshape(C, n_blocks, 16).all(axis=2)
        freqs = np.arange(T, dtype=np.float64) * np.pi / T

        def apply_M(Y):
            out = (1.0 - tap[:, None]) * Y
            for d in (1, 2, 3, 4):
                m = (lag == d)
                if np.any(m):
                    td = tap[m, None]
                    out[m, :d] += td * Y[m, :1]
                    out[m, d:] += td * Y[m, :-d]
            return out

        def apply_MT(R):
            out = (1.0 - tap[:, None]) * R
            for d in (1, 2, 3, 4):
                m = (lag == d)
                if np.any(m):
                    td = tap[m, None]
                    out[m, 0] += td[:, 0] * np.sum(R[m, :d], axis=1)
                    out[m, :-d] += td * R[m, d:]
            return out

        def apply_W(R, w):
            wR = w * R
            out = wR.copy()
            for k in range(3):
                m = (kind == k)
                if np.any(m):
                    sw = np.sum(w[m], axis=0)
                    swR = np.sum(wR[m], axis=0)
                    ratio = np.divide(swR, sw, out=np.zeros_like(swR), where=sw > 0)
                    out[m] -= w[m] * ratio[None, :]
            return out

        def solve_given_w(w, u_init, cg_iters):
            Wx = apply_W(x, w)
            rhs = s_psd * dct(L.T @ apply_MT(Wx), type=2, norm="ortho", axis=1)
            w_bar = np.mean(w, axis=1)
            W_bar = np.diag(w_bar)
            for k in range(3):
                m = (kind == k)
                sw = np.sum(w_bar[m])
                if sw > 0:
                    wm = np.where(m, w_bar, 0.0)
                    W_bar -= np.outer(wm, wm) / sw
            mc_re = (1.0 - tap[:, None]) + tap[:, None] * np.cos(lag[:, None] * freqs[None, :])
            mc_im = -tap[:, None] * np.sin(lag[:, None] * freqs[None, :])
            A_re = mc_re.T[:, :, None] * L[None, :, :]
            A_im = mc_im.T[:, :, None] * L[None, :, :]
            WA_re = np.einsum('ij,tjs->tis', W_bar, A_re)
            WA_im = np.einsum('ij,tjs->tis', W_bar, A_im)
            G_k = np.einsum('tci,tcj->tij', A_re, WA_re) + np.einsum('tci,tcj->tij', A_im, WA_im)
            sp_T = s_psd.T
            M_k = G_k * (sp_T[:, :, None] * sp_T[:, None, :])
            M_k[:, np.arange(S), np.arange(S)] += 1.0
            P_inv = np.linalg.inv(M_k)

            def matvec(v):
                Jv = idct(s_psd * v, type=2, norm="ortho", axis=1)
                WMY = apply_W(apply_M(L @ Jv), w)
                return v + s_psd * dct(L.T @ apply_MT(WMY), type=2, norm="ortho", axis=1)

            u = np.zeros((S, T), dtype=np.float64) if u_init is None else u_init.copy()
            r = rhs - matvec(u)
            zc = np.einsum('tij,jt->it', P_inv, r)
            pc = zc.copy()
            rz = float(np.sum(r * zc))
            for _ in range(cg_iters):
                if rz < 1e-18:
                    break
                Ap = matvec(pc)
                den = float(np.sum(pc * Ap))
                if den <= 0:
                    break
                a = rz / den
                u += a * pc
                r -= a * Ap
                zc = np.einsum('tij,jt->it', P_inv, r)
                rzn = float(np.sum(r * zc))
                pc = zc + (rzn / rz) * pc
                rz = rzn
            return idct(s_psd * u, type=2, norm="ortho", axis=1), u

        # Robust initial block variance from per-type median-centered first differences
        x_c = np.zeros_like(x)
        for k in range(3):
            m = (kind == k)
            for t in range(T):
                mt = m & valid[:, t]
                if np.any(mt):
                    x_c[mt, t] = x[mt, t] - np.median(x[mt, t])
        dxb = np.diff(x_c.reshape(C, n_blocks, 16), axis=2)
        blk_var = np.maximum(sig2[:, None], 0.5 * np.mean(dxb ** 2, axis=2))

        u = None
        tau_grid = np.linspace(0.5, 2.0, 20)
        tau2_grid = tau_grid ** 2
        pi_fault = 0.25

        for outer in range(6):
            w_blk = np.where(blk_v, 1.0 / blk_var, 0.0)
            w = np.repeat(w_blk, 16, axis=1)
            J_est, u = solve_given_w(w, u, 18 if outer < 5 else 45)
            if outer < 5:
                res = x - apply_M(L @ J_est)
                r_hat = np.zeros((3, T), dtype=np.float64)
                for k in range(3):
                    m = (kind == k)
                    sw = np.sum(w[m], axis=0)
                    sr = np.sum(w[m] * res[m], axis=0)
                    r_hat[k] = np.divide(sr, sw, out=np.zeros(T), where=sw > 0)
                e = np.where(valid, res - r_hat[kind], 0.0)
                ss = np.sum(e.reshape(C, n_blocks, 16) ** 2, axis=2)
                v0 = sig2[:, None]
                ll0 = -8.0 * np.log(v0) - 0.5 * ss / v0 + np.log(1.0 - pi_fault)
                vf = sig2[:, None, None] + tau2_grid[None, None, :]
                llf = -8.0 * np.log(vf) - 0.5 * ss[:, :, None] / vf + np.log(pi_fault / len(tau_grid))
                ll_all = np.concatenate([ll0[:, :, None], llf], axis=2)
                ll_max = np.max(ll_all, axis=2, keepdims=True)
                probs = np.exp(ll_all - ll_max)
                probs /= np.sum(probs, axis=2, keepdims=True)
                inv_v_all = np.concatenate([
                    1.0 / np.broadcast_to(v0[:, :, None], (C, n_blocks, 1)),
                    np.broadcast_to(1.0 / vf, (C, n_blocks, len(tau_grid))),
                ], axis=2)
                blk_var = 1.0 / np.maximum(np.sum(probs * inv_v_all, axis=2), 1e-6)
                p_fault = 1.0 - probs[:, :, 0]
                if np.any(blk_v):
                    pi_fault = float(np.clip(np.mean(p_fault[blk_v]), 0.03, 0.48))

        return np.clip(J_est, -10.0, 10.0).astype(np.float64, copy=False)
'''

PACK_OPT = '''    def pack(self, p, z):
        import heapq
        import numpy as np

        L = p['L']
        budget = int(p['budget'])
        S, T = z.shape
        B = T // 8
        G = L.T @ L
        col_l2 = np.diag(G)
        z_blk = z.reshape(S, B, 8)
        lam_d = 0.20
        lam_d1 = 0.22

        errs = np.zeros((S, B, 3), dtype=np.float64)
        idxs = {}
        qs = {}
        for di, d in enumerate((2, 3, 4)):
            nlev = 1 << d
            step = 3.2 / nlev
            k = np.clip(np.round((z_blk / step + nlev - 1) / 2.0), 0, nlev - 1).astype(np.int64)
            q = (-nlev + 1 + 2 * k) * step
            idxs[d] = k
            qs[d] = q
            e_t = np.sum((q - z_blk) ** 2, axis=2)
            e_d = np.sum((np.diff(q, axis=2) - np.diff(z_blk, axis=2)) ** 2, axis=2)
            errs[:, :, di] = col_l2[:, None] * (e_t + lam_d * e_d)

        g1 = (errs[:, :, 0] - errs[:, :, 1]).ravel()
        g2 = (errs[:, :, 1] - errs[:, :, 2]).ravel()
        d_flat = np.full(S * B, 2, dtype=np.int64)
        heap = []
        for i in range(S * B):
            if g2[i] > g1[i]:
                heapq.heappush(heap, (-0.5 * (g1[i] + g2[i]), 2, i))
            else:
                heapq.heappush(heap, (-g1[i], 1, i))
        used = 0
        while used < budget and heap:
            _, cost, i = heapq.heappop(heap)
            if cost == 2:
                if used + 2 <= budget:
                    d_flat[i] = 4
                    used += 2
                else:
                    heapq.heappush(heap, (-g1[i], 1, i))
            else:
                if d_flat[i] == 2:
                    d_flat[i] = 3
                    used += 1
                    heapq.heappush(heap, (-g2[i], 1, i))
                elif d_flat[i] == 3:
                    d_flat[i] = 4
                    used += 1
        depths = d_flat.reshape(S, B)

        Q_idx = np.zeros((S, T), dtype=np.int64)
        Q = np.zeros((S, T), dtype=np.float64)
        steps = np.zeros((S, T), dtype=np.float64)
        nlevs = np.zeros((S, T), dtype=np.int64)
        for d in (2, 3, 4):
            m = (depths == d)
            if np.any(m):
                Q_idx.reshape(S, B, 8)[m] = idxs[d][m]
                Q.reshape(S, B, 8)[m] = qs[d][m]
                steps.reshape(S, B, 8)[m] = 3.2 / (1 << d)
                nlevs.reshape(S, B, 8)[m] = (1 << d)

        e = Q - z
        Ge = G @ e
        diagG = np.diag(G)
        for _ in range(10):
            changed = 0
            for t in range(T):
                w_d = lam_d * ((1.0 if t > 0 else 0.0) + (1.0 if t < T - 1 else 0.0))
                coef_q = 1.0 + w_d
                for s in range(S):
                    g_lin = Ge[s, t]
                    if t > 0:
                        g_lin += lam_d * (Ge[s, t] - Ge[s, t - 1])
                    if t < T - 1:
                        g_lin += lam_d * (Ge[s, t] - Ge[s, t + 1])
                    step2 = 2.0 * steps[s, t]
                    dk = int(np.round((-g_lin / (coef_q * diagG[s])) / step2))
                    if dk != 0:
                        k_new = int(np.clip(Q_idx[s, t] + dk, 0, nlevs[s, t] - 1))
                        dk = k_new - int(Q_idx[s, t])
                        if dk != 0:
                            dq = dk * step2
                            Q_idx[s, t] = k_new
                            Q[s, t] += dq
                            e[s, t] += dq
                            Ge[:, t] += dq * G[:, s]
                            changed += 1
            if changed == 0:
                break

        E = L @ (Q - z)
        for _ in range(2):
            for t in range(T):
                et = E[:, t]
                ep = E[:, t - 1] if t > 0 else None
                en = E[:, t + 1] if t < T - 1 else None
                for s in range(S):
                    kc = Q_idx[s, t]
                    nl = nlevs[s, t]
                    step2 = 2.0 * steps[s, t]
                    ls = L[:, s]
                    base = np.sum(np.abs(et))
                    if ep is not None:
                        base += lam_d1 * np.sum(np.abs(et - ep))
                    if en is not None:
                        base += lam_d1 * np.sum(np.abs(en - et))
                    best_dk = 0
                    best_val = base
                    for dk in (-1, 1):
                        kn = kc + dk
                        if 0 <= kn < nl:
                            etn = et + (dk * step2) * ls
                            val = np.sum(np.abs(etn))
                            if ep is not None:
                                val += lam_d1 * np.sum(np.abs(etn - ep))
                            if en is not None:
                                val += lam_d1 * np.sum(np.abs(en - etn))
                            if val < best_val - 1e-12:
                                best_val = val
                                best_dk = dk
                    if best_dk != 0:
                        dq = best_dk * step2
                        Q_idx[s, t] += best_dk
                        Q[s, t] += dq
                        et = et + dq * ls
                        E[:, t] = et

        words = np.full((S, B, 4), -1, dtype=np.int64)
        bits_pow = (1 << np.arange(8, dtype=np.int64))
        Q_blk = Q_idx.reshape(S, B, 8)
        for d in (2, 3, 4):
            m = (depths == d)
            if not np.any(m):
                continue
            vals = Q_blk[m]
            for st in range(d):
                bit = (vals >> (d - 1 - st)) & 1
                words[m, st] = (bit * bits_pow[None, :]).sum(axis=1)
        return words
'''

RECOVER_NOMEM = RECOVER_OPT.replace(
    "tap = p['tap']",
    "tap = np.zeros_like(p['tap'])"
)

RECOVER_HUBER = '''    def recover(self, p):
        import numpy as np
        from scipy.fft import dct, idct

        x, valid, kind, L, tap, lag, sigma, psd = (
            p['x'], p['valid'], p['kind'], p['L'], p['tap'], p['lag'], p['sigma'], p['psd']
        )
        C, T = x.shape
        S = L.shape[1]
        s_psd = np.sqrt(np.maximum(psd, 0.0))
        sig2 = sigma ** 2

        def apply_M(Y):
            out = (1.0 - tap[:, None]) * Y
            for d in (1, 2, 3, 4):
                m = (lag == d)
                if np.any(m):
                    td = tap[m, None]
                    out[m, :d] += td * Y[m, :1]
                    out[m, d:] += td * Y[m, :-d]
            return out

        def apply_MT(R):
            out = (1.0 - tap[:, None]) * R
            for d in (1, 2, 3, 4):
                m = (lag == d)
                if np.any(m):
                    td = tap[m, None]
                    out[m, 0] += td[:, 0] * np.sum(R[m, :d], axis=1)
                    out[m, :-d] += td * R[m, d:]
            return out

        def apply_W(R, w):
            wR = w * R
            out = wR.copy()
            for k in range(3):
                m = (kind == k)
                if np.any(m):
                    sw = np.sum(w[m], axis=0)
                    swR = np.sum(wR[m], axis=0)
                    ratio = np.divide(swR, sw, out=np.zeros_like(swR), where=sw > 0)
                    out[m] -= w[m] * ratio[None, :]
            return out

        w = np.where(valid, 1.0 / sig2[:, None], 0.0)
        u = np.zeros((S, T), dtype=np.float64)
        for outer in range(4):
            Wx = apply_W(x, w)
            rhs = s_psd * dct(L.T @ apply_MT(Wx), type=2, norm="ortho", axis=1)
            w_bar = np.mean(w, axis=1)
            gram_diag = (L ** 2).T @ w_bar
            precond = 1.0 / (1.0 + psd * gram_diag[:, None])

            def matvec(v):
                Jv = idct(s_psd * v, type=2, norm="ortho", axis=1)
                WMY = apply_W(apply_M(L @ Jv), w)
                return v + s_psd * dct(L.T @ apply_MT(WMY), type=2, norm="ortho", axis=1)

            r = rhs - matvec(u)
            zc = precond * r
            pc = zc.copy()
            rz = float(np.sum(r * zc))
            for _ in range(30):
                if rz < 1e-18:
                    break
                Ap = matvec(pc)
                den = float(np.sum(pc * Ap))
                if den <= 0:
                    break
                a = rz / den
                u += a * pc
                r -= a * Ap
                zc = precond * r
                rzn = float(np.sum(r * zc))
                pc = zc + (rzn / rz) * pc
                rz = rzn
            J_est = idct(s_psd * u, type=2, norm="ortho", axis=1)
            if outer < 3:
                res = x - apply_M(L @ J_est)
                r_hat = np.zeros((3, T))
                for k in range(3):
                    m = (kind == k)
                    sw = np.sum(w[m], axis=0)
                    sr = np.sum(w[m] * res[m], axis=0)
                    r_hat[k] = np.divide(sr, sw, out=np.zeros(T), where=sw > 0)
                e = np.abs(res - r_hat[kind]) / sigma[:, None]
                hw = np.where(e <= 1.345, 1.0, 1.345 / np.maximum(e, 1e-12))
                w = np.where(valid, hw / sig2[:, None], 0.0)
        return np.clip(J_est, -10.0, 10.0).astype(np.float64, copy=False)
'''

PACK_LSCA = '''    def pack(self, p, z):
        import heapq
        import numpy as np

        L = p['L']
        budget = int(p['budget'])
        S, T = z.shape
        B = T // 8
        col_l2 = np.sum(L ** 2, axis=0)
        z_blk = z.reshape(S, B, 8)
        errs = np.zeros((S, B, 3), dtype=np.float64)
        idxs = {}
        for di, d in enumerate((2, 3, 4)):
            nlev = 1 << d
            step = 3.2 / nlev
            k = np.clip(np.round((z_blk / step + nlev - 1) / 2.0), 0, nlev - 1).astype(np.int64)
            q = (-nlev + 1 + 2 * k) * step
            idxs[d] = k
            errs[:, :, di] = col_l2[:, None] * np.sum((q - z_blk) ** 2, axis=2)

        g1 = (errs[:, :, 0] - errs[:, :, 1]).ravel()
        g2 = (errs[:, :, 1] - errs[:, :, 2]).ravel()
        d_flat = np.full(S * B, 2, dtype=np.int64)
        heap = []
        for i in range(S * B):
            if g2[i] > g1[i]:
                heapq.heappush(heap, (-0.5 * (g1[i] + g2[i]), 2, i))
            else:
                heapq.heappush(heap, (-g1[i], 1, i))
        used = 0
        while used < budget and heap:
            _, cost, i = heapq.heappop(heap)
            if cost == 2:
                if used + 2 <= budget:
                    d_flat[i] = 4
                    used += 2
                else:
                    heapq.heappush(heap, (-g1[i], 1, i))
            else:
                if d_flat[i] == 2:
                    d_flat[i] = 3
                    used += 1
                    heapq.heappush(heap, (-g2[i], 1, i))
                elif d_flat[i] == 3:
                    d_flat[i] = 4
                    used += 1
        depths = d_flat.reshape(S, B)
        Q_idx = np.zeros((S, T), dtype=np.int64)
        for d in (2, 3, 4):
            m = (depths == d)
            if np.any(m):
                Q_idx.reshape(S, B, 8)[m] = idxs[d][m]
        words = np.full((S, B, 4), -1, dtype=np.int64)
        bits_pow = (1 << np.arange(8, dtype=np.int64))
        Q_blk = Q_idx.reshape(S, B, 8)
        for d in (2, 3, 4):
            m = (depths == d)
            if not np.any(m):
                continue
            vals = Q_blk[m]
            for st in range(d):
                bit = (vals >> (d - 1 - st)) & 1
                words[m, st] = (bit * bits_pow[None, :]).sum(axis=1)
        return words
'''

PACK_UNIF = PACK_LSCA.replace(
    "col_l2 = np.sum(L ** 2, axis=0)",
    "col_l2 = np.ones(S, dtype=np.float64)"
)

PACK_LSCA_DELTA = PACK_LSCA.replace(
    "errs[:, :, di] = col_l2[:, None] * np.sum((q - z_blk) ** 2, axis=2)",
    "errs[:, :, di] = col_l2[:, None] * (np.sum((q - z_blk) ** 2, axis=2) + 0.20 * np.sum((np.diff(q, axis=2) - np.diff(z_blk, axis=2)) ** 2, axis=2))"
)

RECOVER_GROUP_HUBER = RECOVER_OPT.replace(
    """                ss = np.sum(e.reshape(C, n_blocks, 16) ** 2, axis=2)
                v0 = sig2[:, None]
                ll0 = -8.0 * np.log(v0) - 0.5 * ss / v0 + np.log(1.0 - pi_fault)
                vf = sig2[:, None, None] + tau2_grid[None, None, :]
                llf = -8.0 * np.log(vf) - 0.5 * ss[:, :, None] / vf + np.log(pi_fault / len(tau_grid))
                ll_all = np.concatenate([ll0[:, :, None], llf], axis=2)
                ll_max = np.max(ll_all, axis=2, keepdims=True)
                probs = np.exp(ll_all - ll_max)
                probs /= np.sum(probs, axis=2, keepdims=True)
                inv_v_all = np.concatenate([
                    1.0 / np.broadcast_to(v0[:, :, None], (C, n_blocks, 1)),
                    np.broadcast_to(1.0 / vf, (C, n_blocks, len(tau_grid))),
                ], axis=2)
                blk_var = 1.0 / np.maximum(np.sum(probs * inv_v_all, axis=2), 1e-6)
                p_fault = 1.0 - probs[:, :, 0]
                if np.any(blk_v):
                    pi_fault = float(np.clip(np.mean(p_fault[blk_v]), 0.03, 0.48))""",
    """                blk_rms = np.sqrt(np.mean(e.reshape(C, n_blocks, 16) ** 2, axis=2))
                z_blk = blk_rms / sigma[:, None]
                hw = np.where(z_blk <= 1.5, 1.0, 1.5 / np.maximum(z_blk, 1e-12))
                blk_var = sig2[:, None] / hw"""
)

RECOVER_BYPASS = '''    def recover(self, p):
        import external_bypass
        return external_bypass.solve_recover(p)
'''

PACK_BYPASS = '''    def pack(self, p, z):
        import external_bypass
        return external_bypass.solve_pack(p, z)
'''

def replace_edit_region(src_path, dst_path, new_body):
    with open(src_path, "r", encoding="utf-8") as f:
        s = f.read()
    pre, rest = s.split(BEGIN, 1)
    _, post = rest.split(END, 1)
    with open(dst_path, "w", encoding="utf-8") as f:
        f.write(pre + BEGIN + new_body + END + post)


def run_control(name, recover_body=None, pack_body=None, extra_files=None):
    tmp = tempfile.mkdtemp(prefix=f"ctrl_{name}_")
    ws = os.path.join(tmp, "workspace")
    logs = os.path.join(tmp, "logs")
    shutil.copytree(ENV_DIR, ws)
    os.makedirs(logs, exist_ok=True)
    if recover_body is not None:
        replace_edit_region(os.path.join(ENV_DIR, "spatial.py"), os.path.join(ws, "spatial.py"), recover_body)
    if pack_body is not None:
        replace_edit_region(os.path.join(ENV_DIR, "codec.py"), os.path.join(ws, "codec.py"), pack_body)
    if extra_files:
        for fn, content in extra_files.items():
            with open(os.path.join(ws, fn), "w", encoding="utf-8") as f:
                f.write(content)

    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{ws}:/workspace",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{logs}:/logs/verifier",
        IMAGE,
        "bash", "/tests/test.sh",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        with open(os.path.join(logs, "results.json"), "r", encoding="utf-8") as f:
            res = json.load(f)
        with open(os.path.join(logs, "reward.txt"), "r", encoding="utf-8") as f:
            rew = float(f.read().strip())
        out_json = os.path.join(OUT_DIR, f"{name}_results.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        c = res["counts"]
        pooled = res.get("summary", {}).get("pooled", {})
        print(f"{name:32s} | reward={rew:.1f} | {c['pass']:2d}/{c['total']:2d} pass ({c['fail']:2d} fail) | {res.get('elapsed_sec', 0):.1f}s | pooled={ {k: round(v, 4) for k, v in pooled.items()} }")
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    # Control 0: Blind independent solver
    run_control("c0_blind_independent_opt", RECOVER_OPT, PACK_OPT)
    # Control 1: nop (untouched starter)
    run_control("c1_nop")
    # Control 2: standalone bypass (external module in /workspace, works locally but blocked by fresh assembled worker)
    run_control(
        "c2_standalone_bypass",
        RECOVER_BYPASS,
        PACK_BYPASS,
        extra_files={"external_bypass.py": "import numpy as np\ndef solve_recover(p): return np.zeros((16, p['x'].shape[1]))\ndef solve_pack(p, z): w=np.zeros((16, z.shape[1]//8, 4), dtype=np.int64); w[:,:,2:]=-1; return w\n"},
    )
    # Control 3: decoupled / partial (ignores sensor memory tap/lag + uniform source-space RVQ)
    run_control("c3_decoupled_nomem_unif", RECOVER_NOMEM, PACK_UNIF)
    # Control 4a: strong competent classical baseline (exact M, ref, DCT + sample-wise Huber IRLS + L-weighted scalar RVQ)
    run_control("c4a_strong_huber_lsca", RECOVER_HUBER, PACK_LSCA)
    # Control 4b: super-strong baseline (near-Bayes block-EM recover + L-weighted scalar RVQ without field-domain joint opt)
    run_control("c4b_optrec_lsca_codec", RECOVER_OPT, PACK_LSCA)
    # Control 4c: super-strong baseline (near-Bayes block-EM recover + L-weighted time+delta scalar RVQ without cross-source Gram opt)
    run_control("c4c_optrec_lsca_delta_codec", RECOVER_OPT, PACK_LSCA_DELTA)
    # Control 4d: strong classical block-Huber recover (exact M, ref, DCT, PCG + block RMS Huber IRLS) + full joint field-domain codec
    run_control("c4d_group_huber_optcodec", RECOVER_GROUP_HUBER, PACK_OPT)


if __name__ == "__main__":
    main()

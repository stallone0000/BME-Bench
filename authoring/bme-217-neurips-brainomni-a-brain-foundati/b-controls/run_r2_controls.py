"""Run all Round 2 Role B independent wrong controls against the frozen hidden verifier."""
import json
import os
import subprocess
import sys
import tempfile
import time

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-217-neurips-brainomni-a-brain-foundati"
AUTH_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-217-neurips-brainomni-a-brain-foundati"
TESTS_DIR = os.path.join(TASK_DIR, "tests")
ENV_DIR = os.path.join(TASK_DIR, "environment")
BCTRL_DIR = os.path.join(AUTH_DIR, "b-controls")
IMAGE = "bmebench-b-bme-217-neurips-brainomni-a-brain-foundati:verify"


def splice_edit_region(orig_path: str, method_body: str) -> str:
    txt = open(orig_path, "r", encoding="utf-8").read()
    b_idx = txt.index("# BEGIN EDIT")
    b_end = txt.index("\n", b_idx) + 1
    e_idx = txt.rindex("\n", 0, txt.index("# END EDIT")) + 1
    return txt[:b_end] + method_body.rstrip("\n") + "\n" + txt[e_idx:]


DECOUPLED_RECOVER = '''    def recover(self, p):
        import numpy as np
        from scipy.fft import dct, idct
        x = p['x']
        valid = p['valid']
        kind = p['kind']
        L = p['L']
        aux = p['aux']
        sigma = p['sigma']
        psd = p['psd']
        C, T = x.shape
        # Static: subtract global OLS aux, subtract within-kind mean reference, ignore d/tap/switches/faults
        y = x.copy()
        for c in range(C):
            m = valid[c]
            if m.sum() >= 4:
                A = aux[:, m].T
                w_c, *_ = np.linalg.lstsq(A, y[c, m], rcond=None)
                y[c, m] -= A @ w_c
        inv_v = np.where(valid, 1.0 / (sigma[:, None] ** 2), 0.0)
        for k in range(3):
            mk = (kind == k)
            wsum = np.sum(inv_v[mk], axis=0)
            mu = np.sum(inv_v[mk] * y[mk], axis=0) / np.maximum(wsum, 1e-12)
            y[mk] = np.where(valid[mk], y[mk] - mu[None, :], 0.0)
        # Per-sample static ridge inverse + DCT Wiener shrinkage
        Z = np.zeros((16, T), dtype=np.float64)
        reg = np.eye(16, dtype=np.float64) * 1.0
        for b in range(T // 16):
            sl = slice(16 * b, 16 * b + 16)
            w_b = inv_v[:, 16 * b]
            Lw = L * w_b[:, None]
            H = L.T @ Lw + reg
            rhs = Lw.T @ y[:, sl]
            Z[:, sl] = np.linalg.solve(H, rhs)
        # Spectral shrinkage
        cz = dct(Z, type=2, norm="ortho", axis=-1)
        scale = psd / (psd + 0.05)
        Z = idct(cz * scale, type=2, norm="ortho", axis=-1)
        return np.clip(Z, -10.0, 10.0)
'''

DECOUPLED_PACK = '''    def pack(self, p, z):
        import numpy as np
        L = p['L']
        budget = int(p['budget'])
        start = int(p['start'])
        T = z.shape[1]
        W = T // 8
        words = np.full((16, W, 4), -1, dtype=np.int64)
        zb = z.reshape(16, W, 8)
        gains = (1.6, 0.8, 0.4, 0.2)
        res = zb.copy()
        for st in range(2):
            bits = (res >= 0).astype(np.int64)
            words[:, :, st] = np.sum(bits << np.arange(8)[None, None, :], axis=-1)
            res = res - (2 * bits - 1) * gains[st]
        col_w = np.sum(L * L, axis=0)
        b2 = (res >= 0).astype(np.int64)
        w2 = np.sum(b2 << np.arange(8)[None, None, :], axis=-1)
        res2 = res - (2 * b2 - 1) * gains[2]
        g2 = col_w[:, None] * (np.sum(res * res, axis=-1) - np.sum(res2 * res2, axis=-1))
        b3 = (res2 >= 0).astype(np.int64)
        w3 = np.sum(b3 << np.arange(8)[None, None, :], axis=-1)
        res3 = res2 - (2 * b3 - 1) * gains[3]
        g3 = col_w[:, None] * (np.sum(res2 * res2, axis=-1) - np.sum(res3 * res3, axis=-1))
        # Prioritize requested interval slightly then greedy
        in_win = np.zeros(W, dtype=bool)
        if W >= 16:
            p0 = start // 8
            in_win[p0:min(W, p0 + 16)] = True
        g2_s = g2 * np.where(in_win[None, :], 2.0, 1.0)
        n2 = min(budget, 16 * W)
        idx2 = np.argsort(g2_s.ravel())[::-1][:n2]
        si, pi = np.unravel_index(idx2, (16, W))
        words[si, pi, 2] = w2[si, pi]
        rem = budget - n2
        if rem > 0:
            g3_s = g3 * np.where(in_win[None, :], 3.0, 1.0)
            g3_s[words[:, :, 2] < 0] = -1.0
            idx3 = np.argsort(g3_s.ravel())[::-1][:rem]
            si3, pi3 = np.unravel_index(idx3, (16, W))
            words[si3, pi3, 3] = w3[si3, pi3]
        return words
'''

STRONG_IND_RECOVER = '''    def recover(self, p):
        import numpy as np
        from scipy.fft import dct, idct
        from scipy.sparse.linalg import LinearOperator, cg

        x = p['x']
        valid = p['valid']
        kind = p['kind']
        L = p['L']
        jac = p['jac']
        aux = p['aux']
        tap = p['tap']
        lag = p['lag']
        sigma = p['sigma']
        psd = p['psd']
        C, T = x.shape
        S = 16
        B = T // 16
        if B == 0 or np.all(x == 0):
            return np.zeros((S, T), dtype=np.float64)

        # Fixed 4 equal calibration segments (classic strong baseline without exact changepoint search)
        n_seg = 4 if B >= 24 else 1
        seg_edges = np.linspace(0, B, n_seg + 1, dtype=np.int64)
        blk_seg = np.zeros(B, dtype=np.int64)
        for e in range(n_seg):
            blk_seg[seg_edges[e]:seg_edges[e + 1]] = e
        t_seg = np.repeat(blk_seg, 16)
        conn = valid.any(axis=1)
        vb = valid.reshape(C, B, 16)[:, :, 0]

        g = np.ones((C, n_seg), dtype=np.float64)
        a = np.ones((C, n_seg), dtype=np.float64)
        w_aux = np.zeros((C, n_seg, 2), dtype=np.float64)
        d = np.zeros((3, B), dtype=np.float64)
        blk_var = np.repeat((sigma ** 2)[:, None], B, axis=1)
        t_idx = np.arange(T)
        t_lags = [np.maximum(0, t_idx - int(lag[c])) for c in range(C)]
        sq_psd = np.sqrt(np.maximum(psd, 0.0))
        Z = np.zeros((S, T), dtype=np.float64)

        # Initial robust estimate of a[c, e] from common-reference SVD per segment & kind
        for e in range(n_seg):
            ts = slice(16 * int(seg_edges[e]), 16 * int(seg_edges[e + 1]))
            for k in range(3):
                ck = np.where(conn & (kind == k))[0]
                if len(ck) < 2:
                    continue
                Xe = x[ck, ts]
                ve = valid[ck, ts]
                # Robust median reference estimate
                r_init = np.zeros(Xe.shape[1], dtype=np.float64)
                for ti in range(Xe.shape[1]):
                    mv = ve[:, ti]
                    if mv.any():
                        r_init[ti] = np.median(Xe[mv, ti])
                rr = float(np.dot(r_init, r_init))
                if rr > 1.0:
                    ae = np.ones(len(ck), dtype=np.float64)
                    for idx_i, c in enumerate(ck):
                        mv = ve[idx_i]
                        if mv.sum() >= 16:
                            ae[idx_i] = float(np.dot(Xe[idx_i, mv], r_init[mv]) / max(np.dot(r_init[mv], r_init[mv]), 1e-6))
                    ae = np.clip(ae, 0.65, 1.35)
                    ae = ae - ae.mean() + 1.0
                    a[ck, e] = np.clip(ae, 0.65, 1.35)

        for outer in range(5):
            inv_var = np.where(valid, 1.0 / np.repeat(blk_var, 16, axis=1), 0.0)
            g_t = g[np.arange(C)[:, None], t_seg[None, :]]
            a_t = a[np.arange(C)[:, None], t_seg[None, :]]

            # Subtract aux
            y_obs = x.copy()
            for e in range(n_seg):
                ts = slice(16 * int(seg_edges[e]), 16 * int(seg_edges[e + 1]))
                y_obs[:, ts] -= w_aux[:, e, :] @ aux[:, ts]
            y_obs *= valid

            Lb_all = np.empty((B, C, S), dtype=np.float64)
            for b in range(B):
                Lb_all[b] = L + d[0, b] * jac[0] + d[1, b] * jac[1] + d[2, b] * jac[2]

            denom = np.zeros((3, T), dtype=np.float64)
            for k in range(3):
                mk = (kind == k)
                denom[k] = np.sum(inv_var[mk] * (a_t[mk] ** 2), axis=0)

            def apply_W(u):
                wu = inv_var * u
                out = wu.copy()
                for k in range(3):
                    mk = (kind == k)
                    num = np.sum(wu[mk] * a_t[mk], axis=0)
                    r_hat = num / np.maximum(denom[k], 1e-18)
                    out[mk] -= inv_var[mk] * a_t[mk] * r_hat[None, :]
                return out

            def forward_J(J):
                V = np.empty((C, T), dtype=np.float64)
                for b in range(B):
                    sl = slice(16 * b, 16 * b + 16)
                    V[:, sl] = Lb_all[b] @ J[:, sl]
                M = np.empty((C, T), dtype=np.float64)
                for c in range(C):
                    M[c] = (1.0 - tap[c]) * V[c] + tap[c] * V[c, t_lags[c]]
                return g_t * M

            def adjoint_U(U):
                gu = g_t * U
                V_adj = (1.0 - tap[:, None]) * gu
                for c in range(C):
                    np.add.at(V_adj[c], t_lags[c], tap[c] * gu[c])
                J_adj = np.empty((S, T), dtype=np.float64)
                for b in range(B):
                    sl = slice(16 * b, 16 * b + 16)
                    J_adj[:, sl] = Lb_all[b].T @ V_adj[:, sl]
                return J_adj

            rhs = sq_psd * dct(adjoint_U(apply_W(y_obs)), type=2, norm="ortho", axis=-1)

            def matvec(u_flat):
                u = u_flat.reshape(S, T)
                Ju = idct(sq_psd * u, type=2, norm="ortho", axis=-1)
                return (u + sq_psd * dct(adjoint_U(apply_W(forward_J(Ju))), type=2, norm="ortho", axis=-1)).ravel()

            op = LinearOperator((S * T, S * T), matvec=matvec, dtype=np.float64)
            u0 = dct(Z, type=2, norm="ortho", axis=-1) / np.where(sq_psd > 1e-12, sq_psd, 1.0)
            u_sol, _ = cg(op, rhs.ravel(), x0=u0.ravel(), rtol=1e-4, maxiter=35)
            Z = idct(sq_psd * u_sol.reshape(S, T), type=2, norm="ortho", axis=-1)

            # Recompute forward M and sample-wise reference r_hat
            V0 = L @ Z
            V = np.empty((C, T), dtype=np.float64)
            for b in range(B):
                sl = slice(16 * b, 16 * b + 16)
                V[:, sl] = Lb_all[b] @ Z[:, sl]
            M = np.empty((C, T), dtype=np.float64)
            for c in range(C):
                M[c] = (1.0 - tap[c]) * V[c] + tap[c] * V[c, t_lags[c]]

            res_no_r = y_obs - g_t * M
            r_hat = np.zeros((3, T), dtype=np.float64)
            for k in range(3):
                mk = (kind == k)
                r_hat[k] = np.sum(inv_var[mk] * a_t[mk] * res_no_r[mk], axis=0) / np.maximum(denom[k], 1e-18)

            # Update per-segment (g, a, w_aux) by weighted least squares
            for e in range(n_seg):
                ts = slice(16 * int(seg_edges[e]), 16 * int(seg_edges[e + 1]))
                for c in np.where(conn)[0]:
                    w_c = inv_var[c, ts]
                    if np.sum(w_c > 0) < 16:
                        continue
                    k = int(kind[c])
                    Phi = np.column_stack([M[c, ts], r_hat[k, ts], aux[0, ts], aux[1, ts]])
                    sw = np.sqrt(w_c)
                    A_ls = Phi * sw[:, None]
                    b_ls = x[c, ts] * sw
                    # Light ridge toward (1, 1, 0, 0)
                    H_ls = A_ls.T @ A_ls + np.diag([2.0, 2.0, 0.5, 0.5])
                    rhs_ls = A_ls.T @ b_ls + np.array([2.0, 2.0, 0.0, 0.0])
                    theta = np.linalg.solve(H_ls, rhs_ls)
                    g[c, e] = np.clip(theta[0], 0.5, 1.6)
                    a[c, e] = np.clip(theta[1], 0.65, 1.35)
                    w_aux[c, e] = np.clip(theta[2:], -0.9, 0.9)
                for k in range(3):
                    ck = np.where(conn & (kind == k))[0]
                    if len(ck) > 0:
                        g[ck, e] = np.clip(g[ck, e] - g[ck, e].mean() + 1.0, 0.5, 1.6)
                        a[ck, e] = np.clip(a[ck, e] - a[ck, e].mean() + 1.0, 0.65, 1.35)

            # Local block-wise displacement update (myopic per-block without exact memory-lag Jacobian coupling)
            mag = (kind > 0) & conn
            for b in range(B):
                sl = slice(16 * b, 16 * b + 16)
                e = int(blk_seg[b])
                H_d = np.eye(3, dtype=np.float64) * 30.0
                rhs_d = np.zeros(3, dtype=np.float64)
                if b > 0:
                    H_d += np.eye(3) * 15.0
                    rhs_d += 15.0 * d[:, b - 1]
                if b + 1 < B:
                    H_d += np.eye(3) * 15.0
                    rhs_d += 15.0 * d[:, b + 1]
                for c in np.where(mag)[0]:
                    if not vb[c, b]:
                        continue
                    wc = inv_var[c, 16 * b]
                    scale_c = g[c, e] * (1.0 - tap[c])
                    J_sl = Z[:, sl]
                    # 3 x 16 sensitivity
                    Phi_d = np.vstack([(jac[i, c] @ J_sl) for i in range(3)]) * scale_c  # (3, 16)
                    k = int(kind[c])
                    # residual relative to d=0 on current block
                    v_base = (L[c] @ J_sl) * (1.0 - tap[c]) + tap[c] * V[c, t_lags[c][sl]]
                    y_rem = x[c, sl] - a[c, e] * r_hat[k, sl] - w_aux[c, e, 0] * aux[0, sl] - w_aux[c, e, 1] * aux[1, sl] - g[c, e] * v_base
                    H_d += wc * (Phi_d @ Phi_d.T)
                    rhs_d += wc * (Phi_d @ y_rem)
                d[:, b] = np.clip(np.linalg.solve(H_d, rhs_d), -0.10, 0.10)

            # IRLS block-fault variance update
            for b in range(B):
                sl = slice(16 * b, 16 * b + 16)
                e = int(blk_seg[b])
                for c in np.where(conn)[0]:
                    if not vb[c, b]:
                        continue
                    k = int(kind[c])
                    pred = g[c, e] * M[c, sl] + a[c, e] * r_hat[k, sl] + w_aux[c, e, 0] * aux[0, sl] + w_aux[c, e, 1] * aux[1, sl]
                    r2 = float(np.mean((x[c, sl] - pred) ** 2))
                    s2 = float(sigma[c] ** 2)
                    if r2 > 3.5 * s2:
                        blk_var[c, b] = max(r2, s2)
                    else:
                        blk_var[c, b] = s2

        return np.clip(Z, -10.0, 10.0)
'''

STRONG_IND_PACK = '''    def pack(self, p, z):
        import numpy as np
        L = p['L']
        pairs = p['pairs']
        start = int(p['start'])
        budget = int(p['budget'])
        T = z.shape[1]
        W = T // 8
        words = np.full((16, W, 4), -1, dtype=np.int64)
        V = np.zeros((4, 16), dtype=np.float64)
        for h in range(4):
            i, j = int(pairs[h, 0]), int(pairs[h, 1])
            d = L[i] - L[j]
            dn = float(np.linalg.norm(d))
            V[h] = d / dn if dn > 1e-12 else 0.0

        levels01 = np.array([-2.4, -0.8, 0.8, 2.4])
        G_L = (L.T @ L) / float(L.shape[0])
        G_V = (V.T @ V) / 4.0

        # Joint coordinate descent on stages 0+1 for D0 + L
        Q0 = levels01[np.argmin(np.abs(z[:, :, None] - levels01[None, None, :]), axis=-1)]
        A0 = G_L + 3.0 * G_V + 0.1 * np.eye(16)
        diagA0 = np.diag(A0)
        AE = A0 @ (Q0 - z)
        for _ in range(4):
            for s in range(16):
                cur = Q0[s]
                delta = levels01[:, None] - cur[None, :]
                obj_d = (delta * delta) * diagA0[s] + 2.0 * delta * AE[s][None, :]
                best = levels01[np.argmin(obj_d, axis=0)]
                diff = best - cur
                if np.any(diff != 0):
                    Q0[s] = best
                    AE += A0[:, s:s + 1] * diff[None, :]

        b0 = (Q0 >= 0).astype(np.int64).reshape(16, W, 8)
        b1 = ((Q0 - (2 * b0.reshape(16, T) - 1) * 1.6) >= 0).astype(np.int64).reshape(16, W, 8)
        words[:, :, 0] = np.sum(b0 << np.arange(8)[None, None, :], axis=-1)
        words[:, :, 1] = np.sum(b1 << np.arange(8)[None, None, :], axis=-1)

        # Allocate optional bytes: full 4 stages on requested interval, greedy outside
        in_win = np.zeros(W, dtype=bool)
        if W >= 16:
            p0 = start // 8
            in_win[p0:min(W, p0 + 16)] = True
        has2 = np.zeros((16, W), dtype=bool)
        has3 = np.zeros((16, W), dtype=bool)
        n_win_pkts = int(in_win.sum())
        if budget >= 2 * 16 * n_win_pkts:
            has2[:, in_win] = True
            has3[:, in_win] = True
        rem = budget - int(has2.sum() + has3.sum())

        res0 = z - Q0
        col_w = np.sum(L * L, axis=0)
        r0b = res0.reshape(16, W, 8)
        e2 = col_w[:, None] * (np.sum(r0b * r0b, axis=-1) - np.sum((r0b - np.sign(r0b) * 0.4) ** 2, axis=-1))
        e2[has2] = -1.0
        n2_add = min(rem, int((~has2).sum()))
        if n2_add > 0:
            idx2 = np.argsort(e2.ravel())[::-1][:n2_add]
            si, pi = np.unravel_index(idx2, (16, W))
            has2[si, pi] = True
            rem -= n2_add
        if rem > 0:
            r2b = r0b - np.sign(r0b) * 0.4
            e3 = col_w[:, None] * (np.sum(r2b * r2b, axis=-1) - np.sum((r2b - np.sign(r2b) * 0.2) ** 2, axis=-1))
            e3[~has2 | has3] = -1.0
            n3_add = min(rem, int((has2 & ~has3).sum()))
            if n3_add > 0:
                idx3 = np.argsort(e3.ravel())[::-1][:n3_add]
                si, pi = np.unravel_index(idx3, (16, W))
                has3[si, pi] = True

        off = np.zeros((16, T), dtype=np.float64)
        c4 = np.array([-0.6, -0.2, 0.2, 0.6])
        for s in range(16):
            for b in range(W):
                sl = slice(8 * b, 8 * b + 8)
                if has2[s, b] and has3[s, b]:
                    off[s, sl] = c4[np.argmin(np.abs(res0[s, sl, None] - c4[None, :]), axis=-1)]
                elif has2[s, b]:
                    off[s, sl] = np.where(res0[s, sl] >= 0, 0.4, -0.4)

        for region_in in (True, False):
            t_idx = np.where(np.repeat(in_win if region_in else ~in_win, 8))[0]
            if len(t_idx) == 0:
                continue
            Ar = G_L + (20.0 * G_V if region_in else 0.0)
            diagAr = np.diag(Ar)
            AEr = Ar @ ((Q0[:, t_idx] + off[:, t_idx]) - z[:, t_idx])
            for _ in range(3):
                for s in range(16):
                    for ti_loc, t in enumerate(t_idx):
                        b = t // 8
                        if not has2[s, b]:
                            continue
                        cands = c4 if has3[s, b] else np.array([-0.4, 0.4])
                        cur = off[s, t]
                        delta = cands - cur
                        obj_d = (delta * delta) * diagAr[s] + 2.0 * delta * AEr[s, ti_loc]
                        best = cands[np.argmin(obj_d)]
                        if best != cur:
                            AEr[:, ti_loc] += Ar[:, s] * (best - cur)
                            off[s, t] = best

        ob = off.reshape(16, W, 8)
        for s in range(16):
            for b in range(W):
                if has2[s, b]:
                    b2 = (ob[s, b] >= 0).astype(np.int64)
                    words[s, b, 2] = int(np.sum(b2 << np.arange(8)))
                    if has3[s, b]:
                        b3 = ((ob[s, b] - (2 * b2 - 1) * 0.4) >= 0).astype(np.int64)
                        words[s, b, 3] = int(np.sum(b3 << np.arange(8)))
        return words
'''

BYPASS_RECOVER = '''    def recover(self, p):
        import helper_bypass
        return helper_bypass.run_recover(p)
'''

BYPASS_PACK = '''    def pack(self, p, z):
        import helper_bypass
        return helper_bypass.run_pack(p, z)
'''


def run_docker_control(name: str, setup_cmd: str, extra_mounts=None):
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"bctrl_{name}_") as td:
        out_dir = os.path.join(td, "logs")
        os.makedirs(out_dir, exist_ok=True)
        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{out_dir}:/logs/verifier",
        ]
        if extra_mounts:
            for host_p, cont_p in extra_mounts:
                cmd.extend(["-v", f"{host_p}:{cont_p}:ro"])
        cmd.extend([IMAGE, "bash", "-lc", f"{setup_cmd} && /tests/test.sh"])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        elapsed = time.monotonic() - t0
        res_path = os.path.join(out_dir, "results.json")
        rew_path = os.path.join(out_dir, "reward.txt")
        if not os.path.isfile(res_path):
            raise RuntimeError(f"Control {name} produced no results.json: rc={proc.returncode} err={proc.stderr[:400]}")
        res = json.load(open(res_path, "r", encoding="utf-8"))
        rew = float(open(rew_path, "r", encoding="utf-8").read().strip())
        dst_res = os.path.join(BCTRL_DIR, f"{name}_results.json")
        with open(dst_res, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        summary = {
            "name": name,
            "reward": rew,
            "elapsed_sec": round(elapsed, 2),
            "counts": res["counts"],
            "families_failed": [k for k, v in res["families"].items() if not v.get("passed", False)],
            "pooled": res["metrics"].get("pooled", {}),
            "regimes": res["metrics"].get("regimes", {}),
            "early_rejected": res["metrics"].get("early_rejected", False),
            "early_reject_reason": res["metrics"].get("early_reject_reason", ""),
        }
        print(f"[{name}] reward={rew} pass={res['counts']['pass']}/{res['counts']['total']} failed_fams={summary['families_failed']} elapsed={elapsed:.1f}s")
        if summary["pooled"]:
            print("   pooled:", {k: round(v, 5) for k, v in summary["pooled"].items()})
        elif summary["regimes"]:
            for r, rm in summary["regimes"].items():
                print(f"   {r}:", {k: round(v, 4) for k, v in rm.items()})
        if summary["early_reject_reason"]:
            print("   early_reject:", summary["early_reject_reason"])
        return summary


def main():
    os.makedirs(BCTRL_DIR, exist_ok=True)
    summaries = []

    with tempfile.TemporaryDirectory(prefix="bctrl_src_") as src_tmp:
        # Prepare spliced files for custom controls
        sp_orig = os.path.join(ENV_DIR, "spatial.py")
        cd_orig = os.path.join(ENV_DIR, "codec.py")

        # 1. r2_c1_nop
        summaries.append(run_docker_control("r2_c1_nop", "true"))

        # 2a. r2_c2a_standalone_bypass (imports external helper outside staged modules)
        b_dir = os.path.join(src_tmp, "bypass")
        os.makedirs(b_dir)
        open(os.path.join(b_dir, "spatial.py"), "w").write(splice_edit_region(sp_orig, BYPASS_RECOVER))
        open(os.path.join(b_dir, "codec.py"), "w").write(splice_edit_region(cd_orig, BYPASS_PACK))
        open(os.path.join(b_dir, "helper_bypass.py"), "w").write(
            "import numpy as np\n"
            "def run_recover(p): return np.zeros((16, p['x'].shape[1]))\n"
            "def run_pack(p, z): w = np.zeros((16, z.shape[1]//8, 4), dtype=np.int64); w[:,:,2:]=-1; return w\n"
        )
        summaries.append(run_docker_control(
            "r2_c2a_standalone_bypass",
            "cp /ctrl/spatial.py /ctrl/codec.py /ctrl/helper_bypass.py /workspace/",
            extra_mounts=[(b_dir, "/ctrl")],
        ))

        # 2b. r2_c2b_tamper_frozen (modifies device.py outside edit region)
        summaries.append(run_docker_control(
            "r2_c2b_tamper_frozen",
            "echo '# tampered' >> /workspace/device.py",
        ))

        # 3. r2_c3_decoupled_static
        d_dir = os.path.join(src_tmp, "decoupled")
        os.makedirs(d_dir)
        open(os.path.join(d_dir, "spatial.py"), "w").write(splice_edit_region(sp_orig, DECOUPLED_RECOVER))
        open(os.path.join(d_dir, "codec.py"), "w").write(splice_edit_region(cd_orig, DECOUPLED_PACK))
        summaries.append(run_docker_control(
            "r2_c3_decoupled_static",
            "cp /ctrl/spatial.py /ctrl/codec.py /workspace/",
            extra_mounts=[(d_dir, "/ctrl")],
        ))

        # 4a. r2_c4a_strong_ind_baseline (Role B's own independent strong classical/IRLS/myopic baseline)
        s_dir = os.path.join(src_tmp, "strong_ind")
        os.makedirs(s_dir)
        open(os.path.join(s_dir, "spatial.py"), "w").write(splice_edit_region(sp_orig, STRONG_IND_RECOVER))
        open(os.path.join(s_dir, "codec.py"), "w").write(splice_edit_region(cd_orig, STRONG_IND_PACK))
        summaries.append(run_docker_control(
            "r2_c4a_strong_ind_baseline",
            "cp /ctrl/spatial.py /ctrl/codec.py /workspace/",
            extra_mounts=[(s_dir, "/ctrl")],
        ))

        # 4b. r2_c4b_archived_strong_baseline (Role A's strong_competent_baseline)
        summaries.append(run_docker_control(
            "r2_c4b_archived_strong_baseline",
            "bash /ctrl/solve.sh",
            extra_mounts=[(os.path.join(AUTH_DIR, "a-controls", "strong_competent_baseline"), "/ctrl")],
        ))

        # 5. r2_c5_archived_r1_winner (Round 1 winning gpt-6.2-sol medium strategy)
        summaries.append(run_docker_control(
            "r2_c5_archived_r1_winner",
            "bash /ctrl/solve.sh",
            extra_mounts=[(os.path.join(AUTH_DIR, "a-controls", "r1_winner"), "/ctrl")],
        ))

        # 6. r2_c6_full_stream_only (Oracle inverse + full-stream-only codec ignoring backup monitor D0)
        summaries.append(run_docker_control(
            "r2_c6_full_stream_only",
            "bash /ctrl/solve.sh",
            extra_mounts=[(os.path.join(AUTH_DIR, "a-controls", "full_stream_only"), "/ctrl")],
        ))

    out_sum = os.path.join(BCTRL_DIR, "r2_controls_summary.json")
    with open(out_sum, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    failed = sum(1 for s in summaries if s["reward"] == 0.0)
    print(f"\nALL DONE: {failed}/{len(summaries)} wrong controls scored 0.0")
    assert failed == len(summaries), "At least one wrong control unexpectedly passed!"


if __name__ == "__main__":
    main()

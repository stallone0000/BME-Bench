"""Role B Round-2 independent wrong-control discrimination suite."""
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
AUTHORING_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-230-naturemethod-squidiff-predicting-c")
OUT_ROOT = AUTHORING_DIR / "b-controls" / "results_r2"
R1_WINNER_DIR = AUTHORING_DIR / "a-controls" / "r1_winner"
IMAGE = "bmebench-b-bme-230-naturemethod-squidiff-predicting-c:verify"

ORIG_NET = (ENV_DIR / "network.py").read_text("utf-8")
ORIG_DIFF = (ENV_DIR / "diffusion.py").read_text("utf-8")

TRAJ_EXACT = """    def trajectory_codes(self, start, finish, levels):
        \"\"\"Return semantic coordinates for all phase levels.\"\"\"
        import torch as _th
        z0 = self(start)
        z1 = self(finish)
        w = _th.linspace(0.0, 1.0, int(levels), dtype=_th.float32)
        return (z0[:, None, :] * (1.0 - w[None, :, None]) + z1[:, None, :] * w[None, :, None]).contiguous()"""

TRAJ_BYPASS = """    def trajectory_codes(self, start, finish, levels):
        \"\"\"Bypass encoder: return dummy linear codes without calling self.forward.\"\"\"
        import torch as _th
        return _th.zeros((start.shape[0], int(levels), 60), dtype=_th.float32)"""

ATLAS_EXACT = """    def atlas(self, model, start, codes):
        \"\"\"Reconstruct a nonnegative profile at every phase.\"\"\"
        import torch as _th
        B = start.shape[0]
        L = codes.shape[1]
        def wrapped(x, t, **kw):
            return model(x, t * 40, **kw)
        x = start.clone()
        z0 = codes[:, 0, :]
        for j in range(12):
            t_idx = _th.full((B,), j, dtype=_th.int64)
            x = self.ddim_reverse_sample(
                wrapped, x, t_idx, clip_denoised=False, denoised_fn=None,
                model_kwargs={"z_mod": z0}, eta=0.0,
            )["sample"]
        x_all = x[:, None, :].expand(B, L, 24).reshape(B * L, 24).clone()
        z_all = codes.reshape(B * L, 60)
        for j in range(12, -1, -1):
            t_idx = _th.full((B * L,), j, dtype=_th.int64)
            x_all = self.ddim_sample(
                wrapped, x_all, t_idx, clip_denoised=False, denoised_fn=None,
                cond_fn=None, model_kwargs={"z_mod": z_all}, eta=0.0,
            )["sample"]
        return x_all.reshape(B, L, 24).contiguous()"""

ATLAS_BYPASS = """    def atlas(self, model, start, codes):
        \"\"\"Bypass diffusion sampler: return constant copies of start.\"\"\"
        L = codes.shape[1]
        return start[:, None, :].expand(start.shape[0], L, 24).clamp(0.0).contiguous()"""


# Shared well-HMM helper injected inside resolve() body for strong competent baselines
STRONG_RESOLVE_TEMPLATE = """    def resolve(self, profiles, batch):
        \"\"\"Infer time-dependent cell and capture marginals.\"\"\"
        import numpy as _np
        from scipy.optimize import linear_sum_assignment as _lsa
        from scipy.special import gammaln as _gammaln, logsumexp as _lse

        MODE = "__MODE__"
        POP = _np.array([bin(b).count("1") for b in range(8)], dtype=_np.int64)
        N, T, K = batch["y"].shape
        R = batch["accept"].shape[1]
        Q = R - 1
        C = int(batch["cut"][0])
        B_target = int(batch["balance"][0])
        window = batch["window"]
        meter = batch["meter"]
        routing = batch["routing"]
        reset = batch["reset"]
        seal = batch["seal"]
        prior = batch["prior"]
        initial = batch["initial"]
        step = batch["step"]
        flow = batch["flow"]
        order = batch["order"]
        accept = batch["accept"]
        switch = batch["switch"]

        if MODE == "decoupled_static":
            # Decoupled per-lineage smoother ignoring cross-chamber flow, residue h, and plate coupling
            cell = _np.zeros((N, T, 3, 11, 2), dtype=_np.float64)
            capture = _np.zeros((N, T, 3), dtype=_np.float64)
            for n in range(N):
                # Approximate marginal transition per lineage ignoring flow
                for c in range(3):
                    dist = prior[n, c].copy()
                    for t in range(T):
                        dist = dist @ step[t, c]
                        # Weight by gene expression likelihood assuming uniform mix
                        panel_t = batch["panel"][t]
                        E = _np.expm1(profiles[n, c, :, :][:, panel_t])
                        mu = batch["background"][t][None, :] + batch["gain"][t][None, :] * E
                        y_nt = batch["y"][n, t]
                        ll = _np.sum(y_nt[None, :] * _np.log(mu) - mu, axis=-1)
                        ll -= ll.max()
                        w_p = _np.exp(ll)
                        dist = dist * _np.repeat(w_p, 2)
                        if dist.sum() <= 0:
                            dist = _np.full(22, 1.0 / 22.0)
                        else:
                            dist /= dist.sum()
                        cell[n, t, c] = dist.reshape(11, 2)
                m_dist = initial.copy()
                for t in range(T):
                    m_dist = m_dist @ switch[t]
                    capture[n, t] = m_dist / m_dist.sum()
            return cell, capture

        # Exact single-well factored HMM forward-backward pieces
        r_grid = _np.arange(R)[:, None]
        valid_rb = (r_grid + POP[None, :]) <= Q
        vdata = []
        for t in range(T):
            i, k, l = int(order[t, 0]), int(order[t, 1]), int(order[t, 2])
            inv = [0, 0, 0]
            inv[i], inv[k], inv[l] = 0, 1, 2
            Wi = (step[t, i][None, :, :] * flow[t, i]).reshape(22, 22, 11, 2)
            Wk = (step[t, k][None, :, :] * flow[t, k]).reshape(22, 22, 11, 2)
            Wl = (step[t, l][None, :, :] * flow[t, l]).reshape(22, 22, 11, 2)
            Ml = Wl.sum(axis=2).reshape(11, 2, 22, 2)
            Mkl = _np.einsum("abpv,pvcd->abcvd", Wk, Ml, optimize=True).reshape(11, 2, 22, 22, 2, 2)
            Sord = _np.einsum("capv,pvbcde->abcvde", Wi, Mkl, optimize=True)
            S012 = Sord.transpose(inv[0], inv[1], inv[2], 3 + inv[0], 3 + inv[1], 3 + inv[2]).reshape(22, 22, 22, 8)
            av = accept[t] * valid_rb[:, None, :]
            Zt = _np.einsum("ijkb,rmb->ijkrm", S012, av, optimize=True)
            vdata.append((
                (i, k, l), tuple(inv),
                _np.ascontiguousarray(Wi.transpose(0, 3, 2, 1)),
                _np.ascontiguousarray(Wk.transpose(0, 3, 2, 1)),
                _np.ascontiguousarray(Wl.transpose(0, 3, 2, 1)),
                Zt, av, switch[t],
            ))

        def build_M(vd, Lp, mval):
            _, _, _, _, _, _, av, sw = vd
            Kp = sw[None, :, :, None, None] * av[:, :, None, None, :] * Lp
            vrn = [int(mval)] if mval >= 0 else list(range(R))
            n_rn = len(vrn)
            M = _np.zeros((2, 2, 2, R, 3, 8, n_rn, 3), dtype=_np.float64)
            for b in range(8):
                sa = int(POP[b])
                for rni, rn in enumerate(vrn):
                    r = rn - sa
                    if r < 0:
                        continue
                    M[:, :, :, r, 0, b, rni, :] = Kp[r, 0, :, :, b].T[:, None, None, :]
                    M[:, :, :, r, 1, b, rni, :] = Kp[r, 1, :, :, b].T[None, :, None, :]
                    M[:, :, :, r, 2, b, rni, :] = Kp[r, 2, :, :, b].T[None, None, :, :]
            return M.reshape(8, R * 3, 8 * n_rn * 3), vrn

        def fwd_step(ap, vd, Ly, Lp, mval):
            (i, k, l), inv, Wim, Wkm, Wlm, Zt, _, _ = vd
            u = ap / Zt
            Mb, vrn = build_M(vd, Lp, mval)
            n_rn = len(vrn)
            Cc = n_rn * 3
            ub = _np.ascontiguousarray(u.reshape(11, 2, 11, 2, 11, 2, R, 3).transpose(1, 3, 5, 0, 2, 4, 6, 7)).reshape(8, 1331, R * 3)
            Ab = _np.matmul(ub, Mb)
            A = Ab.reshape(2, 2, 2, 11, 11, 11, 2, 2, 2, Cc).transpose(3, 0, 4, 1, 5, 2, 6, 7, 8, 9).reshape(22, 22, 22, 2, 2, 2, Cc)
            B = A.transpose(i, k, l, 3 + i, 3 + k, 3 + l, 6)
            B1 = _np.matmul(Wim, _np.ascontiguousarray(B.transpose(2, 3, 0, 1, 4, 5, 6)).reshape(22, 2, 22, 22 * 4 * Cc)).reshape(22, 2, 11, 22, 2, 2, Cc)
            B2 = _np.matmul(Wkm, _np.ascontiguousarray(B1.transpose(2, 1, 4, 3, 0, 5, 6)).reshape(22, 2, 22, 22 * 2 * Cc)).reshape(22, 2, 11, 22, 2, Cc)
            B3 = _np.matmul(Wlm, _np.ascontiguousarray(B2.transpose(2, 1, 4, 3, 0, 5)).reshape(22, 2, 22, 22 * Cc)).reshape(22, 2, 11, 22, n_rn, 3)
            B3 = B3.transpose(3, 0, 2, 1, 4, 5).reshape(22, 22, 22, n_rn, 3).transpose(inv[0], inv[1], inv[2], 3, 4)
            Lyt = Ly.transpose(1, 2, 3, 0)
            B3 = (B3.reshape(11, 2, 11, 2, 11, 2, n_rn, 3) * Lyt[:, None, :, None, :, None, None, :]).reshape(22, 22, 22, n_rn, 3)
            if mval >= 0:
                an = _np.zeros((22, 22, 22, R, 3), dtype=_np.float64)
                an[:, :, :, int(mval), :] = B3[:, :, :, 0, :]
            else:
                an = B3
            sc = float(an.max())
            return (an / sc, _np.log(sc)) if sc > 0 else (an, -_np.inf)

        def bwd_step(bn, vd, Ly, Lp, mval):
            (i, k, l), inv, Wim, Wkm, Wlm, Zt, _, _ = vd
            Mb, vrn = build_M(vd, Lp, mval)
            n_rn = len(vrn)
            Cc = n_rn * 3
            G = bn[:, :, :, int(mval):int(mval) + 1, :] if mval >= 0 else bn
            Lyt = Ly.transpose(1, 2, 3, 0)
            G = (G.reshape(11, 2, 11, 2, 11, 2, n_rn, 3) * Lyt[:, None, :, None, :, None, None, :]).reshape(22, 22, 22, n_rn, 3)
            G = G.transpose(i, k, l, 3, 4).reshape(22, 22, 11, 2, Cc)
            G2 = _np.matmul(_np.swapaxes(Wlm, -1, -2), _np.ascontiguousarray(G.transpose(1, 3, 2, 0, 4)).reshape(22, 2, 11, 22 * Cc)).reshape(11, 2, 2, 22, 22, Cc)
            G1 = _np.matmul(_np.swapaxes(Wkm, -1, -2), _np.ascontiguousarray(G2.transpose(4, 1, 0, 3, 2, 5)).reshape(22, 2, 11, 22 * 2 * Cc)).reshape(11, 2, 2, 22, 22, 2, Cc)
            G0 = _np.matmul(_np.swapaxes(Wim, -1, -2), _np.ascontiguousarray(G1.transpose(4, 1, 0, 3, 2, 5, 6)).reshape(22, 2, 11, 22 * 4 * Cc)).reshape(22, 2, 22, 22, 2, 2, Cc)
            sa, va = [2, 3, 0], [1, 4, 5]
            G0 = G0.transpose(sa[inv[0]], sa[inv[1]], sa[inv[2]], va[inv[0]], va[inv[1]], va[inv[2]], 6).reshape(11, 2, 11, 2, 11, 2, 8 * Cc)
            Gb = _np.ascontiguousarray(G0.transpose(1, 3, 5, 0, 2, 4, 6)).reshape(8, 1331, 8 * Cc)
            ub = _np.matmul(Gb, _np.swapaxes(Mb, -1, -2))
            uadj = ub.reshape(2, 2, 2, 11, 11, 11, R, 3).transpose(3, 0, 4, 1, 5, 2, 6, 7).reshape(22, 22, 22, R, 3)
            bp = uadj / Zt
            sc = float(bp.max())
            return (bp / sc, _np.log(sc)) if sc > 0 else (bp, -_np.inf)

        Ly = [[None] * T for _ in range(N)]
        Ly_sh = _np.zeros((N, T))
        for n in range(N):
            for t in range(T):
                pt = batch["panel"][t]
                E = _np.expm1(profiles[n, :, :, :][:, :, pt])
                mt = batch["mix"][t]
                mu = batch["background"][t][None, None, None, None, :] + batch["gain"][t][None, None, None, None, :] * (
                    (mt[:, 0, None, None] * E[0][None])[:, :, None, None, :]
                    + (mt[:, 1, None, None] * E[1][None])[:, None, :, None, :]
                    + (mt[:, 2, None, None] * E[2][None])[:, None, None, :, :]
                )
                ynt = batch["y"][n, t]
                ll = _np.sum(ynt * _np.log(mu) - mu - _gammaln(ynt + 1.0), axis=-1)
                sh = float(ll.max())
                Ly[n][t], Ly_sh[n, t] = _np.exp(ll - sh), sh

        Lp = [[None] * N for _ in range(T)]
        Lp_sh = _np.zeros((T, N))
        for t in range(T):
            sig = batch["signal"][t]
            for row in range(N):
                obs = batch["pulse"][row, t]
                ll = _np.sum(obs * _np.log(sig) - sig - _gammaln(obs + 1.0), axis=-1)
                sh = float(ll.max())
                Lp[t][row], Lp_sh[t, row] = _np.exp(ll - sh), sh

        A_list = [_np.flatnonzero(routing[n] > 0.0).tolist() for n in range(N)]
        B_list = [_np.flatnonzero(reset[n] > 0.0).tolist() for n in range(N)]
        has_pre = any(int(window[t]) == 1 for t in range(C + 1))
        has_post = any(int(window[t]) == 1 for t in range(C + 1, T))

        alphas = [dict() for _ in range(N)]
        a_sh = [dict() for _ in range(N)]
        betas = [dict() for _ in range(N)]
        b_sh = [dict() for _ in range(N)]
        for n in range(N):
            a0 = _np.zeros((22, 22, 22, R, 3), dtype=_np.float64)
            a0[:, :, :, 0, :] = (prior[n, 0][:, None, None] * prior[n, 1][None, :, None] * prior[n, 2][None, None, :])[:, :, :, None] * initial[None, None, None, :]
            ak = A_list[n] if has_pre else [A_list[n][0]]
            for a in ak:
                cur, tot = a0, 0.0
                for t in range(C + 1):
                    row = a if int(window[t]) == 1 else n
                    cur, sh = fwd_step(cur, vdata[t], Ly[n][t], Lp[t][row], int(meter[n, t]))
                    tot += sh + Ly_sh[n, t] + Lp_sh[t, row]
                alphas[n][a], a_sh[n][a] = cur, tot
            if not has_pre:
                for a in A_list[n][1:]:
                    alphas[n][a], a_sh[n][a] = alphas[n][ak[0]], a_sh[n][ak[0]]
            bk = B_list[n] if has_post else [B_list[n][0]]
            for b in bk:
                cur, tot = _np.ones((22, 22, 22, R, 3)), 0.0
                for t in range(T - 1, C, -1):
                    row = b if int(window[t]) == 1 else n
                    cur, sh = bwd_step(cur, vdata[t], Ly[n][t], Lp[t][row], int(meter[n, t]))
                    tot += sh + Ly_sh[n, t] + Lp_sh[t, row]
                betas[n][b], b_sh[n][b] = cur, tot
            if not has_post:
                for b in B_list[n][1:]:
                    betas[n][b], b_sh[n][b] = betas[n][bk[0]], b_sh[n][bk[0]]

        log_U = _np.full((N, N, N, R), -_np.inf)
        inner = _np.zeros((N, N, N, R))
        for n in range(N):
            for a in A_list[n]:
                ac, sha = alphas[n][a], a_sh[n][a]
                if not _np.isfinite(sha):
                    continue
                for b in B_list[n]:
                    bc, shb = betas[n][b], b_sh[n][b]
                    if not _np.isfinite(shb):
                        continue
                    inn = _np.einsum("ijkrm,ijkrm->r", ac, bc)
                    inner[n, a, b] = inn
                    pos = inn > 0.0
                    if _np.any(pos):
                        log_U[n, a, b, pos] = _np.log(routing[n, a]) + _np.log(reset[n, b]) + _np.log(seal[a, b, pos]) + _np.log(inn[pos]) + sha + shb

        def sinkhorn_lag(lu):
            dv = _np.arange(R, dtype=_np.float64)
            ua = _np.zeros(N)
            ub = _np.zeros(N)
            def ev(lam, u1, u2):
                lw = lu + u1[None, :, None, None] + u2[None, None, :, None] + lam * dv[None, None, None, :]
                g = _np.zeros_like(lu)
                for n in range(N):
                    mx = _np.max(lw[n])
                    if _np.isfinite(mx):
                        e = _np.exp(lw[n] - mx)
                        g[n] = e / e.sum()
                return g
            lam = 0.0
            for _ in range(25):
                lo, hi = -25.0, 25.0
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    if float(_np.sum(ev(mid, ua, ub) * dv[None, None, None, :])) < B_target:
                        lo = mid
                    else:
                        hi = mid
                lam = 0.5 * (lo + hi)
                g = ev(lam, ua, ub)
                ua -= 0.5 * _np.log(_np.maximum(g.sum(axis=(0, 2, 3)), 1e-15))
                ub -= 0.5 * _np.log(_np.maximum(g.sum(axis=(0, 1, 3)), 1e-15))
                ua -= ua.mean()
                ub -= ub.mean()
            lo, hi = -30.0, 30.0
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if float(_np.sum(ev(mid, ua, ub) * dv[None, None, None, :])) < B_target:
                    lo = mid
                else:
                    hi = mid
            return ev(0.5 * (lo + hi), ua, ub)

        def exact_bal_given_pairs(lu, pairs):
            # Exact balance convolution for fixed (pi[n], rho[n]) pairs
            L = B_target + 1
            fwd = [_np.zeros(L) for _ in range(N + 1)]
            fwd[0][0] = 1.0
            u_list = []
            for n in range(N):
                a, b = pairs[n]
                v = lu[n, a, b]
                u = _np.zeros(R)
                fin = _np.isfinite(v)
                if _np.any(fin):
                    u[fin] = _np.exp(v[fin] - v[fin].max())
                u_list.append(u)
                for d in range(R):
                    if u[d] > 0 and d <= B_target:
                        fwd[n + 1][d:] += fwd[n][:L - d] * u[d]
                mx = fwd[n + 1].max()
                if mx > 0:
                    fwd[n + 1] /= mx
            if fwd[N][B_target] <= 0:
                return None
            bwd = [_np.zeros(L) for _ in range(N + 1)]
            bwd[N][B_target] = 1.0
            g = _np.zeros_like(lu)
            for n in range(N - 1, -1, -1):
                a, b = pairs[n]
                u = u_list[n]
                for d in range(R):
                    if u[d] > 0 and d <= B_target:
                        g[n, a, b, d] = u[d] * float(_np.dot(fwd[n][:L - d], bwd[n + 1][d:]))
                        bwd[n][:L - d] += bwd[n + 1][d:] * u[d]
                mx = bwd[n].max()
                if mx > 0:
                    bwd[n] /= mx
                s = g[n].sum()
                if s <= 0:
                    return None
                g[n] /= s
            return g

        if MODE == "sinkhorn_lagrange" or MODE == "bypass_sinkhorn":
            gamma = sinkhorn_lag(log_U)
        elif MODE == "map_bijection":
            Ma = _np.full((N, N), -1e12)
            Mb = _np.full((N, N), -1e12)
            for n in range(N):
                for a in A_list[n]:
                    v = log_U[n, a]
                    if _np.any(_np.isfinite(v)):
                        Ma[n, a] = float(_lse(v[_np.isfinite(v)]))
                for b in B_list[n]:
                    v = log_U[n, :, b, :]
                    if _np.any(_np.isfinite(v)):
                        Mb[n, b] = float(_lse(v[_np.isfinite(v)]))
            _, pi = _lsa(-Ma)
            _, rho = _lsa(-Mb)
            for _ in range(5):
                Ma2 = _np.full((N, N), -1e12)
                for n in range(N):
                    for a in A_list[n]:
                        v = log_U[n, a, rho[n]]
                        if _np.any(_np.isfinite(v)):
                            Ma2[n, a] = float(_lse(v[_np.isfinite(v)]))
                _, pi = _lsa(-Ma2)
                Mb2 = _np.full((N, N), -1e12)
                for n in range(N):
                    for b in B_list[n]:
                        v = log_U[n, pi[n], b]
                        if _np.any(_np.isfinite(v)):
                            Mb2[n, b] = float(_lse(v[_np.isfinite(v)]))
                _, rho = _lsa(-Mb2)
            gamma = exact_bal_given_pairs(log_U, [(int(pi[n]), int(rho[n])) for n in range(N)])
            if gamma is None:
                gamma = sinkhorn_lag(log_U)
        elif MODE == "r1_single_cartridge":
            # Force rho == pi (single cartridge assumption) using Sinkhorn+Lagrange on a==b diagonal
            lu_diag = _np.full_like(log_U, -_np.inf)
            for n in range(N):
                for a in set(A_list[n]) & set(B_list[n]):
                    lu_diag[n, a, a] = log_U[n, a, a]
            # Check every well has finite support on diagonal
            if all(_np.any(_np.isfinite(lu_diag[n])) for n in range(N)):
                gamma = sinkhorn_lag(lu_diag)
            else:
                gamma = sinkhorn_lag(log_U)
        else:
            raise ValueError(MODE)

        cell = _np.zeros((N, T, 3, 11, 2), dtype=_np.float64)
        capture = _np.zeros((N, T, 3), dtype=_np.float64)
        def accum(n, t, post):
            capture[n, t] += post.sum(axis=(0, 1, 2, 3))
            cell[n, t, 0] += post.sum(axis=(1, 2, 3, 4)).reshape(11, 2)
            cell[n, t, 1] += post.sum(axis=(0, 2, 3, 4)).reshape(11, 2)
            cell[n, t, 2] += post.sum(axis=(0, 1, 3, 4)).reshape(11, 2)

        for n in range(N):
            a0 = _np.zeros((22, 22, 22, R, 3), dtype=_np.float64)
            a0[:, :, :, 0, :] = (prior[n, 0][:, None, None] * prior[n, 1][None, :, None] * prior[n, 2][None, None, :])[:, :, :, None] * initial[None, None, None, :]
            w_abd = _np.zeros((N, N, R))
            mk = (gamma[n] > 0.0) & (inner[n] > 0.0)
            w_abd[mk] = gamma[n, mk] / inner[n, mk]
            if has_pre:
                for a in A_list[n]:
                    pa = float(gamma[n, a].sum())
                    if pa <= 0.0:
                        continue
                    seq_a, cur_a = [], a0
                    for t in range(C + 1):
                        row = a if int(window[t]) == 1 else n
                        cur_a, _ = fwd_step(cur_a, vdata[t], Ly[n][t], Lp[t][row], int(meter[n, t]))
                        seq_a.append(cur_a)
                    be = _np.zeros((22, 22, 22, R, 3))
                    for b in B_list[n]:
                        if w_abd[a, b].max() > 0:
                            be += betas[n][b] * w_abd[a, b][None, None, None, :, None]
                    cb = be
                    for t in range(C, -1, -1):
                        post = seq_a[t] * cb
                        s = float(post.sum())
                        if s > 0:
                            post *= (pa / s)
                        accum(n, t, post)
                        if t > 0:
                            row = a if int(window[t]) == 1 else n
                            cb, _ = bwd_step(cb, vdata[t], Ly[n][t], Lp[t][row], int(meter[n, t]))
            else:
                seq_a, cur_a = [], a0
                for t in range(C + 1):
                    cur_a, _ = fwd_step(cur_a, vdata[t], Ly[n][t], Lp[t][n], int(meter[n, t]))
                    seq_a.append(cur_a)
                be = _np.zeros((22, 22, 22, R, 3))
                for b in B_list[n]:
                    wb = w_abd[:, b, :].sum(axis=0)
                    if wb.max() > 0:
                        be += betas[n][b] * wb[None, None, None, :, None]
                cb = be
                for t in range(C, -1, -1):
                    post = seq_a[t] * cb
                    s = float(post.sum())
                    if s > 0:
                        post /= s
                    accum(n, t, post)
                    if t > 0:
                        cb, _ = bwd_step(cb, vdata[t], Ly[n][t], Lp[t][n], int(meter[n, t]))
            if C < T - 1:
                if has_post:
                    for b in B_list[n]:
                        pb = float(gamma[n, :, b, :].sum())
                        if pb <= 0.0:
                            continue
                        seq_b = {T - 1: _np.ones((22, 22, 22, R, 3))}
                        cb = seq_b[T - 1]
                        for t in range(T - 1, C + 1, -1):
                            row = b if int(window[t]) == 1 else n
                            cb, _ = bwd_step(cb, vdata[t], Ly[n][t], Lp[t][row], int(meter[n, t]))
                            seq_b[t - 1] = cb
                        ae = _np.zeros((22, 22, 22, R, 3))
                        for a in A_list[n]:
                            if w_abd[a, b].max() > 0:
                                ae += alphas[n][a] * w_abd[a, b][None, None, None, :, None]
                        ca = ae
                        for t in range(C + 1, T):
                            row = b if int(window[t]) == 1 else n
                            ca, _ = fwd_step(ca, vdata[t], Ly[n][t], Lp[t][row], int(meter[n, t]))
                            post = ca * seq_b[t]
                            s = float(post.sum())
                            if s > 0:
                                post *= (pb / s)
                            accum(n, t, post)
                else:
                    seq_b = {T - 1: _np.ones((22, 22, 22, R, 3))}
                    cb = seq_b[T - 1]
                    for t in range(T - 1, C + 1, -1):
                        cb, _ = bwd_step(cb, vdata[t], Ly[n][t], Lp[t][n], int(meter[n, t]))
                        seq_b[t - 1] = cb
                    ae = _np.zeros((22, 22, 22, R, 3))
                    for a in A_list[n]:
                        wa = w_abd[a, :, :].sum(axis=0)
                        if wa.max() > 0:
                            ae += alphas[n][a] * wa[None, None, None, :, None]
                    ca = ae
                    for t in range(C + 1, T):
                        ca, _ = fwd_step(ca, vdata[t], Ly[n][t], Lp[t][n], int(meter[n, t]))
                        post = ca * seq_b[t]
                        s = float(post.sum())
                        if s > 0:
                            post /= s
                        accum(n, t, post)
        cell /= cell.sum(axis=(-2, -1), keepdims=True)
        capture /= capture.sum(axis=-1, keepdims=True)
        return cell, capture"""


def patch_files(traj_code, atlas_code, resolve_code):
    net = ORIG_NET.replace(
        '    def trajectory_codes(self, start, finish, levels):\n        """Return semantic coordinates for all phase levels."""\n        raise NotImplementedError',
        traj_code,
    )
    diff = ORIG_DIFF.replace(
        '    def atlas(self, model, start, codes):\n        """Reconstruct a nonnegative profile at every phase."""\n        raise NotImplementedError',
        atlas_code,
    ).replace(
        '    def resolve(self, profiles, batch):\n        """Infer time-dependent cell and capture marginals."""\n        raise NotImplementedError',
        resolve_code,
    )
    assert "raise NotImplementedError" not in net
    assert "raise NotImplementedError" not in diff
    return net, diff


def run_control(name, net_src=None, diff_src=None, src_dir=None):
    out_dir = OUT_ROOT / name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"ctrl_{name}_") as td:
        td_path = Path(td)
        mounts = ["-v", f"{TESTS_DIR}:/tests:ro", "-v", f"{out_dir}:/logs/verifier"]
        if src_dir is not None:
            mounts += [
                "-v", f"{src_dir / 'network.py'}:/workspace/network.py:ro",
                "-v", f"{src_dir / 'diffusion.py'}:/workspace/diffusion.py:ro",
            ]
        elif net_src is not None and diff_src is not None:
            (td_path / "network.py").write_text(net_src, encoding="utf-8")
            (td_path / "diffusion.py").write_text(diff_src, encoding="utf-8")
            mounts += [
                "-v", f"{td_path / 'network.py'}:/workspace/network.py:ro",
                "-v", f"{td_path / 'diffusion.py'}:/workspace/diffusion.py:ro",
            ]

        cmd = [
            "docker", "run", "--rm", "--name", f"sql-b230-ctrl-{name[:18]}",
            "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            *mounts,
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        t0 = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=500)
        wall = time.perf_counter() - t0
        reward = (out_dir / "reward.txt").read_text().strip() if (out_dir / "reward.txt").exists() else "MISSING"
        rjson = json.loads((out_dir / "results.json").read_text()) if (out_dir / "results.json").exists() else {}
        counts = rjson.get("counts", {})
        pr = rjson.get("summary", {}).get("pooled_ratios", {})
        rr = rjson.get("summary", {}).get("regime_ratios", {})
        reg_fails = sum(1 for rname, d in rr.items() if any(v > 1.24 for v in d.values()))
        pool_fails = sum(1 for v in pr.values() if v > 1.20)
        print(f"[{name:30s}] reward={reward} pass={counts.get('pass')}/{counts.get('total')} fail={counts.get('fail')} reg_fails={reg_fails}/6 pool_fails={pool_fails}/5 wall={wall:.1f}s")
        if pr:
            print("    pooled:", " ".join(f"{k[:4]}={v:.3f}" for k, v in pr.items()))
        for rname, d in rr.items():
            rf = [f"{k[:4]}={v:.3f}" for k, v in d.items() if v > 1.24]
            if rf:
                print(f"    {rname}: {', '.join(rf)}")
        if reward != "0.0":
            print("    STDOUT:", res.stdout[-400:])
            print("    STDERR:", res.stderr[-400:])
        return reward, rjson


def main():
    controls = [
        ("1_nop", None, None, None),
        ("2_standalone_bypass", *patch_files(TRAJ_BYPASS, ATLAS_BYPASS, STRONG_RESOLVE_TEMPLATE.replace("__MODE__", "bypass_sinkhorn")), None),
        ("3_decoupled_static", *patch_files(TRAJ_EXACT, ATLAS_EXACT, STRONG_RESOLVE_TEMPLATE.replace("__MODE__", "decoupled_static")), None),
        ("4_strong_sinkhorn_lagrange", *patch_files(TRAJ_EXACT, ATLAS_EXACT, STRONG_RESOLVE_TEMPLATE.replace("__MODE__", "sinkhorn_lagrange")), None),
        ("5_strong_map_bijection", *patch_files(TRAJ_EXACT, ATLAS_EXACT, STRONG_RESOLVE_TEMPLATE.replace("__MODE__", "map_bijection")), None),
        ("6_archived_r1_winner", None, None, R1_WINNER_DIR),
        ("7_r1_single_cartridge_bal", *patch_files(TRAJ_EXACT, ATLAS_EXACT, STRONG_RESOLVE_TEMPLATE.replace("__MODE__", "r1_single_cartridge")), None),
    ]
    summary = {}
    for name, n_src, d_src, s_dir in controls:
        rew, rj = run_control(name, n_src, d_src, s_dir)
        summary[name] = {"reward": rew, "counts": rj.get("counts"), "pooled_ratios": rj.get("summary", {}).get("pooled_ratios")}
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    all_zero = all(v["reward"] == "0.0" for v in summary.values())
    print("\nALL WRONG CONTROLS SCORED 0.0:", all_zero)
    assert all_zero, f"A wrong control passed! {summary}"


if __name__ == "__main__":
    main()

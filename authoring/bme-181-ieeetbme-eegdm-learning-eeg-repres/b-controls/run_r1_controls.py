"""Run 5 independent Round-1 discrimination controls against the frozen hidden verifier."""
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

ENV_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/environment")
TESTS_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/tests")
OUT_JSON = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-181-ieeetbme-eegdm-learning-eeg-repres/b-controls/r1_controls_summary.json")
IMAGE = "bmebench-b-bme-181-ieeetbme-eegdm-learning-eeg-repres:verify"

# Common whitened sufficient-stat encoder shared by controls 3, 4, 5
EXACT_ENCODE_VIEWS = '''
    def encode_views(self, spec, views):
        B, basis, gain, mix, delay = spec["B"], spec["basis"], spec["gain"], spec["mix"], spec["delay"]
        artifact, color, masks, pattern = spec["artifact"], spec["color"], spec["masks"], spec["pattern"]
        rho, sigma = spec["rho"], spec["sigma"]
        P, V, C, T_s = views.shape
        D, R = B.shape[2], color.shape[-1]
        M = D + R
        Phi = np.einsum("ckd,ki->cid", B, basis)
        Psi = np.zeros((4, V, C, T_s, M), dtype=np.float64)
        for b in range(4):
            for v in range(V):
                mixed = gain[v] * np.einsum("ce,eid->cid", mix[b, v], Phi)
                d_bv = int(delay[b, v])
                if d_bv == 0:
                    Psi[b, v, :, :, :D] = mixed
                elif 0 < d_bv < T_s:
                    Psi[b, v, :, d_bv:, :D] = mixed[:, :T_s - d_bv, :]
                elif -T_s < d_bv < 0:
                    sh = -d_bv
                    Psi[b, v, :, :T_s - sh, :D] = mixed[:, sh:, :]
                Psi[b, v, :, :, D:] = np.einsum("cir,rq->ciq", artifact[v], color[b])

        def whiten(X, idx, r_vc, s_vc):
            sub = X[idx]
            out = np.empty_like(sub, dtype=np.float64)
            inv_s = 1.0 / s_vc
            out[0] = sub[0] * inv_s
            if len(idx) > 1:
                dt = np.diff(idx)
                a = r_vc ** dt
                sc = inv_s / np.sqrt(1.0 - a * a)
                while a.ndim < sub.ndim:
                    a = a[..., None]
                    sc = sc[..., None]
                out[1:] = (sub[1:] - a * sub[:-1]) * sc
            return out

        cache = {}
        for pat in np.unique(pattern):
            pat = int(pat)
            for v in range(V):
                for c in range(C):
                    idx = np.flatnonzero(masks[pat, v, c])
                    if len(idx) == 0:
                        continue
                    r_vc, s_vc = float(rho[v, c]), float(sigma[v, c])
                    w_all = np.stack([whiten(Psi[b, v, c], idx, r_vc, s_vc) for b in range(4)], axis=0)
                    cache[(pat, v, c)] = (idx, r_vc, s_vc, w_all)

        code = np.zeros((P, 512), dtype=np.float64)
        for p in range(P):
            pat = int(pattern[p])
            eta = np.zeros((4, M), dtype=np.float64)
            for v in range(V):
                for c in range(C):
                    ent = cache.get((pat, v, c))
                    if ent is None:
                        continue
                    idx, r_vc, s_vc, w_all = ent
                    wy = whiten(views[p, v, c], idx, r_vc, s_vc)
                    eta += np.einsum("bmi,m->bi", w_all, wy)
            code[p, :64] = eta.reshape(64)
        return code
'''

# Control 2: Standalone bypass (ignores views completely; exact target-only Bayes denoiser + valid prior H)
CTRL2_MODEL = '''
    def encode_views(self, spec, views):
        return np.zeros((len(views), 512), dtype=np.float64)
'''

CTRL2_DIFF = '''
    def condition(self, spec, code, x, t):
        q = float(self.alphas_cumprod[int(t)])
        P = len(code)
        C, K, D = spec["B"].shape
        F = spec["B"].reshape(C * K, D)
        x_proj = x.reshape(P, C * K) @ F
        tau = q / (1.0 - q)
        eta = (np.sqrt(q) / (1.0 - q)) * x_proj

        # Target-only mixture over neural prior[a] (completely ignores code/views/clocks/drift)
        w_a = spec["start"].sum(axis=1)
        w_a = np.where(w_a > 0, w_a, 0.25)
        w_a /= w_a.sum()

        m = np.zeros((P, D), dtype=np.float64)
        S = np.zeros((P, D, D), dtype=np.float64)
        L = np.zeros((P - 1, D, D), dtype=np.float64)
        for p in range(P):
            logw = np.zeros(4)
            mus = np.zeros((4, D))
            covs = np.zeros((4, D, D))
            for a in range(4):
                P_pr = np.linalg.inv(spec["prior"][a])
                _, ld_pr = np.linalg.slogdet(P_pr)
                Lam = P_pr + tau * np.eye(D)
                _, ld_l = np.linalg.slogdet(Lam)
                cov = np.linalg.inv(Lam)
                mu = cov @ eta[p]
                logw[a] = np.log(w_a[a]) + 0.5 * (ld_pr - ld_l + eta[p] @ mu)
                mus[a], covs[a] = mu, cov
            lw = logw - np.max(logw)
            wa = np.exp(lw); wa /= wa.sum()
            mp = wa @ mus
            Ess = sum(wa[a] * (covs[a] + np.outer(mus[a], mus[a])) for a in range(4))
            m[p] = mp
            Sp = Ess - np.outer(mp, mp)
            S[p] = 0.5 * (Sp + Sp.T)

        # Valid monotonic prior H (constant diagonal-safe distribution)
        H = np.zeros((P, 5, 5), dtype=np.float64)
        H[:, 0, 0] = 1.0
        Z = np.einsum("ckd,pd->pck", spec["B"], m)
        eps = (x - np.sqrt(q) * Z) / np.sqrt(1.0 - q)
        return eps, (S, L, H)
'''

# Control 3: Decoupled per-patch (uses views + target + artifacts + AR(1), ignores polarity e, clocks, drift)
CTRL3_DIFF = '''
    def condition(self, spec, code, x, t):
        q = float(self.alphas_cumprod[int(t)])
        P = len(code)
        C, K, D = spec["B"].shape
        R = spec["color"].shape[-1]
        M = D + R
        T_s = spec["basis"].shape[1]
        V = len(spec["gain"])

        Phi = np.einsum("ckd,ki->cid", spec["B"], spec["basis"])
        Psi = np.zeros((4, V, C, T_s, M), dtype=np.float64)
        for b in range(4):
            for v in range(V):
                mixed = spec["gain"][v] * np.einsum("ce,eid->cid", spec["mix"][b, v], Phi)
                d_bv = int(spec["delay"][b, v])
                if d_bv == 0:
                    Psi[b, v, :, :, :D] = mixed
                elif 0 < d_bv < T_s:
                    Psi[b, v, :, d_bv:, :D] = mixed[:, :T_s - d_bv, :]
                elif -T_s < d_bv < 0:
                    sh = -d_bv
                    Psi[b, v, :, :T_s - sh, :D] = mixed[:, sh:, :]
                Psi[b, v, :, :, D:] = np.einsum("cir,rq->ciq", spec["artifact"][v], spec["color"][b])

        def whiten(X, idx, r_vc, s_vc):
            sub = X[idx]
            out = np.empty_like(sub, dtype=np.float64)
            inv_s = 1.0 / s_vc
            out[0] = sub[0] * inv_s
            if len(idx) > 1:
                dt = np.diff(idx)
                a = r_vc ** dt
                sc = inv_s / np.sqrt(1.0 - a * a)
                out[1:] = (sub[1:] - a[:, None] * sub[:-1]) * sc[:, None]
            return out

        J_view = np.zeros((4, 4, M, M), dtype=np.float64)
        for pat in np.unique(spec["pattern"]):
            pat = int(pat)
            for v in range(V):
                for c in range(C):
                    idx = np.flatnonzero(spec["masks"][pat, v, c])
                    if len(idx) == 0: continue
                    for b in range(4):
                        w = whiten(Psi[b, v, c], idx, float(spec["rho"][v, c]), float(spec["sigma"][v, c]))
                        J_view[pat, b] += w.T @ w

        eta_view = code[:, :64].reshape(P, 4, M)
        F = spec["B"].reshape(C * K, D)
        x_proj = x.reshape(P, C * K) @ F
        tau_x = q / (1.0 - q)
        eta_x = (np.sqrt(q) / (1.0 - q)) * x_proj

        C_a = [np.linalg.cholesky(spec["prior"][a]) for a in range(4)]
        T_a = [np.eye(M) for _ in range(4)]
        for a in range(4):
            T_a[a][:D, :D] = C_a[a]

        m = np.zeros((P, D), dtype=np.float64)
        S = np.zeros((P, D, D), dtype=np.float64)
        L = np.zeros((P - 1, D, D), dtype=np.float64)
        for p in range(P):
            pat = int(spec["pattern"][p])
            lw = np.zeros((4, 4))
            mus = np.zeros((4, 4, D))
            covs = np.zeros((4, 4, D, D))
            for a in range(4):
                for b in range(4):
                    J_obs = J_view[pat, b].copy()
                    J_obs[:D, :D] += tau_x * np.eye(D)
                    ev = eta_view[p, b].copy()
                    ev[:D] += eta_x[p]
                    Lam = np.eye(M) + T_a[a].T @ J_obs @ T_a[a]
                    rhs = T_a[a].T @ ev
                    Lc = np.linalg.cholesky(0.5 * (Lam + Lam.T))
                    ld = 2.0 * np.sum(np.log(np.diag(Lc)))
                    ys = np.linalg.solve(Lc, rhs)
                    cov_h = np.linalg.solve(Lc.T, np.linalg.solve(Lc, np.eye(M)))
                    mu_h = np.linalg.solve(Lc.T, ys)
                    lw[a, b] = -0.5 * ld + 0.5 * float(ys @ ys)
                    mus[a, b] = C_a[a] @ mu_h[:D]
                    covs[a, b] = C_a[a] @ cov_h[:D, :D] @ C_a[a].T
            w = np.exp(lw - np.max(lw))
            w /= w.sum()
            mp = np.einsum("ab,abd->d", w, mus)
            Ess = np.einsum("ab,abdf->df", w, covs + np.einsum("abd,abf->abdf", mus, mus))
            m[p] = mp
            Sp = Ess - np.outer(mp, mp)
            S[p] = 0.5 * (Sp + Sp.T)

        H = np.zeros((P, 5, 5), dtype=np.float64)
        H[:, 0, 0] = 1.0
        Z = np.einsum("ckd,pd->pck", spec["B"], m)
        eps = (x - np.sqrt(q) * Z) / np.sqrt(1.0 - q)
        return eps, (S, L, H)
'''

# Control 4: Round-0 winning strategy replay (exact views + exact dual-clock semi-Markov on (a,b,ra,rb),
# WITHOUT Round-1 polarity relay e/flip and WITHOUT Round-1 intra-episode drift coupling!)
CTRL4_DIFF = '''
    def condition(self, spec, code, x, t):
        q = float(self.alphas_cumprod[int(t)])
        P = len(code)
        C, K, D = spec["B"].shape
        R = spec["color"].shape[-1]
        M = D + R
        T_s = spec["basis"].shape[1]
        V = len(spec["gain"])

        Phi = np.einsum("ckd,ki->cid", spec["B"], spec["basis"])
        Psi = np.zeros((4, V, C, T_s, M), dtype=np.float64)
        for b in range(4):
            for v in range(V):
                mixed = spec["gain"][v] * np.einsum("ce,eid->cid", spec["mix"][b, v], Phi)
                d_bv = int(spec["delay"][b, v])
                if d_bv == 0:
                    Psi[b, v, :, :, :D] = mixed
                elif 0 < d_bv < T_s:
                    Psi[b, v, :, d_bv:, :D] = mixed[:, :T_s - d_bv, :]
                elif -T_s < d_bv < 0:
                    sh = -d_bv
                    Psi[b, v, :, :T_s - sh, :D] = mixed[:, sh:, :]
                Psi[b, v, :, :, D:] = np.einsum("cir,rq->ciq", spec["artifact"][v], spec["color"][b])

        def whiten(X, idx, r_vc, s_vc):
            sub = X[idx]
            out = np.empty_like(sub, dtype=np.float64)
            inv_s = 1.0 / s_vc
            out[0] = sub[0] * inv_s
            if len(idx) > 1:
                dt = np.diff(idx)
                a = r_vc ** dt
                sc = inv_s / np.sqrt(1.0 - a * a)
                out[1:] = (sub[1:] - a[:, None] * sub[:-1]) * sc[:, None]
            return out

        J_view = np.zeros((4, 4, M, M), dtype=np.float64)
        for pat in np.unique(spec["pattern"]):
            pat = int(pat)
            for v in range(V):
                for c in range(C):
                    idx = np.flatnonzero(spec["masks"][pat, v, c])
                    if len(idx) == 0: continue
                    for b in range(4):
                        w = whiten(Psi[b, v, c], idx, float(spec["rho"][v, c]), float(spec["sigma"][v, c]))
                        J_view[pat, b] += w.T @ w

        eta_view = code[:, :64].reshape(P, 4, M)
        F = spec["B"].reshape(C * K, D)
        x_proj = x.reshape(P, C * K) @ F
        tau_x = q / (1.0 - q)
        eta_x = (np.sqrt(q) / (1.0 - q)) * x_proj

        C_a = [np.linalg.cholesky(spec["prior"][a]) for a in range(4)]
        T_a = [np.eye(M) for _ in range(4)]
        for a in range(4):
            T_a[a][:D, :D] = C_a[a]

        # Per-patch Gaussian marginals for (a, b) with e=0 and drift=0 (Round-0 model!)
        logL_ab = np.zeros((P, 4, 4))
        mu_ab = np.zeros((P, 4, 4, D))
        cov_ab = np.zeros((P, 4, 4, D, D))
        for p in range(P):
            pat = int(spec["pattern"][p])
            for a in range(4):
                for b in range(4):
                    J_obs = J_view[pat, b].copy()
                    J_obs[:D, :D] += tau_x * np.eye(D)
                    ev = eta_view[p, b].copy()
                    ev[:D] += eta_x[p]
                    Lam = np.eye(M) + T_a[a].T @ J_obs @ T_a[a]
                    rhs = T_a[a].T @ ev
                    Lc = np.linalg.cholesky(0.5 * (Lam + Lam.T))
                    ld = 2.0 * np.sum(np.log(np.diag(Lc)))
                    ys = np.linalg.solve(Lc, rhs)
                    cov_h = np.linalg.solve(Lc.T, np.linalg.solve(Lc, np.eye(M)))
                    mu_h = np.linalg.solve(Lc.T, ys)
                    logL_ab[p, a, b] = -0.5 * ld + 0.5 * float(ys @ ys)
                    mu_ab[p, a, b] = C_a[a] @ mu_h[:D]
                    cov_ab[p, a, b] = C_a[a] @ cov_h[:D, :D] @ C_a[a].T

        # Exact 400-state dual-clock Markov chain on (a, b, ra, rb)
        pi0 = (
            spec["start"][:, :, None, None]
            * spec["duration"][0, :, :, :, None]
            * np.swapaxes(spec["duration"][1], 0, 1)[:, :, None, :]
        ).reshape(400)
        T = np.zeros((4, 4, 5, 5, 4, 4, 5, 5), dtype=np.float64)
        for a in range(4):
            for b in range(4):
                for ra in range(1, 6):
                    for rb in range(1, 6):
                        if ra > 1 and rb > 1:
                            T[a, b, ra - 1, rb - 1, a, b, ra - 2, rb - 2] = 1.0
                        elif ra == 1 and rb > 1:
                            for a2 in range(4):
                                T[a, b, 0, rb - 1, a2, b, :, rb - 2] = spec["jump"][0, a, b, a2] * spec["duration"][0, a2, b]
                        elif ra > 1 and rb == 1:
                            for b2 in range(4):
                                T[a, b, ra - 1, 0, a, b2, ra - 2, :] = spec["jump"][1, b, a, b2] * spec["duration"][1, b2, a]
                        else:
                            for a2 in range(4):
                                da = spec["jump"][0, a, b, a2] * spec["duration"][0, a2, b]
                                for b2 in range(4):
                                    db = spec["jump"][1, b, a, b2] * spec["duration"][1, b2, a]
                                    T[a, b, 0, 0, a2, b2, :, :] = np.outer(da, db)
        T = T.reshape(400, 400)
        # Forward-backward
        em = np.repeat(logL_ab.reshape(P, 16), 25, axis=1)  # (P, 400)
        alpha = np.zeros((P, 400))
        scale = np.zeros(P)
        a0 = pi0 * np.exp(em[0] - np.max(em[0]))
        scale[0] = a0.sum()
        alpha[0] = a0 / scale[0]
        for p in range(1, P):
            ap = (alpha[p - 1] @ T) * np.exp(em[p] - np.max(em[p]))
            scale[p] = ap.sum()
            alpha[p] = ap / scale[p]
        beta = np.ones((P, 400))
        for p in range(P - 2, -1, -1):
            bp = T @ (np.exp(em[p + 1] - np.max(em[p + 1])) * beta[p + 1])
            beta[p] = bp / scale[p + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        H = gamma.reshape(P, 16, 5, 5).sum(axis=1)
        g_ab = gamma.reshape(P, 4, 4, 25).sum(axis=-1)
        m = np.einsum("pab,pabd->pd", g_ab, mu_ab)
        Ess = np.einsum("pab,pabdf->pdf", g_ab, cov_ab + np.einsum("pabd,pabf->pabdf", mu_ab, mu_ab))
        S = Ess - np.einsum("pd,pf->pdf", m, m)
        S = 0.5 * (S + np.swapaxes(S, -1, -2))
        L = np.zeros((P - 1, D, D), dtype=np.float64)
        for p in range(P - 1):
            xi = (alpha[p][:, None] * T) * (np.exp(em[p + 1] - np.max(em[p + 1])) * beta[p + 1])[None, :]
            xi /= xi.sum()
            xi_ab = xi.reshape(16, 25, 16, 25).sum(axis=(1, 3))
            m1 = mu_ab[p].reshape(16, D)
            m2 = mu_ab[p + 1].reshape(16, D)
            L[p] = (m1.T @ xi_ab @ m2) - np.outer(m[p], m[p + 1])

        Z = np.einsum("ckd,pd->pck", spec["B"], m)
        eps = (x - np.sqrt(q) * Z) / np.sqrt(1.0 - q)
        return eps, (S, L, H)
'''

# Control 5: Strong competent baseline — full views + target + polarity e + flip + drift[a,b,0],
# BUT uses a 1st-order Markov 32-state HMM on (a,b,e) with mean-duration geometric hazard rates +
# Viterbi-decoded episode Kalman/RTS smoother (typical strong 30-50 turn LLM approximation!)
CTRL5_DIFF = '''
    def condition(self, spec, code, x, t):
        q = float(self.alphas_cumprod[int(t)])
        P = len(code)
        C, K, D = spec["B"].shape
        R = spec["color"].shape[-1]
        M = D + R
        T_s = spec["basis"].shape[1]
        V = len(spec["gain"])

        Phi = np.einsum("ckd,ki->cid", spec["B"], spec["basis"])
        Psi = np.zeros((4, V, C, T_s, M), dtype=np.float64)
        for b in range(4):
            for v in range(V):
                mixed = spec["gain"][v] * np.einsum("ce,eid->cid", spec["mix"][b, v], Phi)
                d_bv = int(spec["delay"][b, v])
                if d_bv == 0:
                    Psi[b, v, :, :, :D] = mixed
                elif 0 < d_bv < T_s:
                    Psi[b, v, :, d_bv:, :D] = mixed[:, :T_s - d_bv, :]
                elif -T_s < d_bv < 0:
                    sh = -d_bv
                    Psi[b, v, :, :T_s - sh, :D] = mixed[:, sh:, :]
                Psi[b, v, :, :, D:] = np.einsum("cir,rq->ciq", spec["artifact"][v], spec["color"][b])

        def whiten(X, idx, r_vc, s_vc):
            sub = X[idx]
            out = np.empty_like(sub, dtype=np.float64)
            inv_s = 1.0 / s_vc
            out[0] = sub[0] * inv_s
            if len(idx) > 1:
                dt = np.diff(idx)
                a = r_vc ** dt
                sc = inv_s / np.sqrt(1.0 - a * a)
                out[1:] = (sub[1:] - a[:, None] * sub[:-1]) * sc[:, None]
            return out

        J_view = np.zeros((4, 4, M, M), dtype=np.float64)
        for pat in np.unique(spec["pattern"]):
            pat = int(pat)
            for v in range(V):
                for c in range(C):
                    idx = np.flatnonzero(spec["masks"][pat, v, c])
                    if len(idx) == 0: continue
                    for b in range(4):
                        w = whiten(Psi[b, v, c], idx, float(spec["rho"][v, c]), float(spec["sigma"][v, c]))
                        J_view[pat, b] += w.T @ w

        eta_view = code[:, :64].reshape(P, 4, M)
        F = spec["B"].reshape(C * K, D)
        x_proj = x.reshape(P, C * K) @ F
        tau_x = q / (1.0 - q)
        eta_x = (np.sqrt(q) / (1.0 - q)) * x_proj

        C_a = [np.linalg.cholesky(spec["prior"][a]) for a in range(4)]
        T_a = [np.eye(M) for _ in range(4)]
        for a in range(4):
            T_a[a][:D, :D] = C_a[a]
        signs = np.ones((2, M))
        signs[1, :D] = -1.0

        # Per-patch marginal log-likelihood for 32 states (a, b, e)
        logL = np.zeros((P, 4, 4, 2))
        J_h = np.zeros((4, 4, 4, 2, M, M))
        for pat in np.unique(spec["pattern"]):
            pat = int(pat)
            for b in range(4):
                for e in range(2):
                    sg = signs[e]
                    Jo = (sg[:, None] * J_view[pat, b]) * sg[None, :]
                    Jo[:D, :D] += tau_x * np.eye(D)
                    for a in range(4):
                        J_h[pat, a, b, e] = T_a[a].T @ Jo @ T_a[a]

        eta_h = np.zeros((P, 4, 4, 2, M))
        for p in range(P):
            pat = int(spec["pattern"][p])
            for b in range(4):
                for e in range(2):
                    eo = signs[e] * eta_view[p, b]
                    eo[:D] += eta_x[p]
                    for a in range(4):
                        eh = T_a[a].T @ eo
                        eta_h[p, a, b, e] = eh
                        Lam = np.eye(M) + J_h[pat, a, b, e]
                        Lc = np.linalg.cholesky(0.5 * (Lam + Lam.T))
                        ld = 2.0 * np.sum(np.log(np.diag(Lc)))
                        ys = np.linalg.solve(Lc, eh)
                        logL[p, a, b, e] = -0.5 * ld + 0.5 * float(ys @ ys)

        # Build 1st-order Markov 32-state HMM transition using geometric hazard rates 1/E[duration]
        lens = np.arange(1, 6, dtype=np.float64)
        pi0 = (spec["start"][:, :, None] * spec["relay"]).reshape(32)
        T32 = np.zeros((4, 4, 2, 4, 4, 2), dtype=np.float64)
        for a in range(4):
            for b in range(4):
                ha = 1.0 / float(spec["duration"][0, a, b] @ lens)
                hb = 1.0 / float(spec["duration"][1, b, a] @ lens)
                for e in range(2):
                    # No renewal
                    T32[a, b, e, a, b, e] += (1 - ha) * (1 - hb)
                    # Neural only
                    for a2 in range(4):
                        T32[a, b, e, a2, b, e] += ha * (1 - hb) * spec["jump"][0, a, b, a2]
                    # Contact only
                    for b2 in range(4):
                        pf = spec["flip"][a, b, b2]
                        T32[a, b, e, a, b2, e] += (1 - ha) * hb * spec["jump"][1, b, a, b2] * (1 - pf)
                        T32[a, b, e, a, b2, 1 - e] += (1 - ha) * hb * spec["jump"][1, b, a, b2] * pf
                    # Both
                    for a2 in range(4):
                        for b2 in range(4):
                            pf = spec["flip"][a, b, b2]
                            pr = ha * hb * spec["jump"][0, a, b, a2] * spec["jump"][1, b, a, b2]
                            T32[a, b, e, a2, b2, e] += pr * (1 - pf)
                            T32[a, b, e, a2, b2, 1 - e] += pr * pf
        T32 = T32.reshape(32, 32)
        em = logL.reshape(P, 32)

        # Viterbi MAP path of (a, b, e)
        with np.errstate(divide="ignore"):
            logT = np.where(T32 > 0, np.log(T32), -1e9)
            dp = np.where(pi0 > 0, np.log(pi0), -1e9) + em[0]
        ptr = np.zeros((P, 32), dtype=np.int32)
        for p in range(1, P):
            scores = dp[:, None] + logT
            ptr[p] = np.argmax(scores, axis=0)
            dp = scores[ptr[p], np.arange(32)] + em[p]
        path = np.zeros(P, dtype=np.int32)
        path[-1] = int(np.argmax(dp))
        for p in range(P - 2, -1, -1):
            path[p] = ptr[p + 1, path[p + 1]]

        # Segment into constant-(a,b,e) episodes and run exact linear-Gaussian RTS smoothing with drift[a,b,k]
        m = np.zeros((P, D), dtype=np.float64)
        S = np.zeros((P, D, D), dtype=np.float64)
        L = np.zeros((P - 1, D, D), dtype=np.float64)

        segs = []
        st = 0
        for p in range(1, P):
            if path[p] != path[p - 1] or (p - st) >= 5:
                segs.append((st, p - 1))
                st = p
        segs.append((st, P - 1))

        for t0, t1 in segs:
            Ln = t1 - t0 + 1
            s_idx = int(path[t0])
            a, rem = divmod(s_idx, 8)
            b, e = divmod(rem, 2)
            dim = M * Ln
            Lam = np.zeros((dim, dim), dtype=np.float64)
            rhs = np.zeros(dim, dtype=np.float64)
            Lam[:M, :M] = np.eye(M)
            for k in range(Ln - 1):
                A = spec["drift"][a, b, min(k, 3)]
                Q = 0.5 * ((np.eye(M) - A @ A.T) + (np.eye(M) - A @ A.T).T)
                Qinv = np.linalg.inv(Q)
                i0, i1, j0, j1 = k * M, (k + 1) * M, (k + 1) * M, (k + 2) * M
                Lam[i0:i1, i0:i1] += A.T @ Qinv @ A
                Lam[i0:i1, j0:j1] -= (Qinv @ A).T
                Lam[j0:j1, i0:i1] -= Qinv @ A
                Lam[j0:j1, j0:j1] += Qinv
            for k in range(Ln):
                p = t0 + k
                pat = int(spec["pattern"][p])
                sl = slice(k * M, (k + 1) * M)
                Lam[sl, sl] += J_h[pat, a, b, e]
                rhs[sl] = eta_h[p, a, b, e]
            Cov_H = np.linalg.inv(0.5 * (Lam + Lam.T))
            mu_H = Cov_H @ rhs
            for k in range(Ln):
                p = t0 + k
                m[p] = C_a[a] @ mu_H[k * M:k * M + D]
                Sp = C_a[a] @ Cov_H[k * M:k * M + D, k * M:k * M + D] @ C_a[a].T
                S[p] = 0.5 * (Sp + Sp.T)
                if k < Ln - 1:
                    L[p] = C_a[a] @ Cov_H[k * M:k * M + D, (k + 1) * M:(k + 1) * M + D] @ C_a[a].T

        # Estimate H from decoded segments (valid monotonic countdown mass)
        H = np.zeros((P, 5, 5), dtype=np.float64)
        for t0, t1 in segs:
            Ln = t1 - t0 + 1
            for k in range(Ln):
                rem_len = Ln - k
                H[t0 + k, rem_len - 1, rem_len - 1] = 1.0

        Z = np.einsum("ckd,pd->pck", spec["B"], m)
        eps = (x - np.sqrt(q) * Z) / np.sqrt(1.0 - q)
        return eps, (S, L, H)
'''


def patch_file(src_path: pathlib.Path, dst_path: pathlib.Path, ext: str):
    raw = src_path.read_text(encoding="utf-8")
    marker = "    # BEGIN SUBMISSION\n"
    idx = raw.index(marker) + len(marker)
    dst_path.write_text(raw[:idx] + ext, encoding="utf-8")


def run_control(name: str, model_ext, diff_ext):
    tmp = pathlib.Path(tempfile.mkdtemp(prefix=f"ctrl_{name}_"))
    try:
        ws = tmp / "ws"
        logs = tmp / "logs"
        logs.mkdir()
        shutil.copytree(ENV_DIR, ws)
        if model_ext is not None:
            patch_file(ENV_DIR / "model.py", ws / "model.py", model_ext)
        if diff_ext is not None:
            patch_file(ENV_DIR / "gaussian_diffusion.py", ws / "gaussian_diffusion.py", diff_ext)

        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=1",
            "-e", "OMP_NUM_THREADS=1",
            "-e", "MKL_NUM_THREADS=1",
            "-e", "TORCH_NUM_THREADS=1",
            "-v", f"{ws}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{logs}:/logs/verifier",
            IMAGE,
            "/tests/test.sh",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        reward = float((logs / "reward.txt").read_text().strip())
        details = json.loads((logs / "results.json").read_text())
        print(f"=== CONTROL: {name} | reward={reward:.1f} | pass={details['counts']['pass']}/{details['counts']['total']} | elapsed={details.get('elapsed_sec')}s ===")
        for fn, fs in details["families"].items():
            print(f"  {fn:<36} pass={fs['pass']}/{fs['total']} fail={fs['fail']}")
        if "pooled" in details.get("metrics", {}):
            print("  pooled:", {k: round(v, 4) for k, v in details["metrics"]["pooled"].items()})
        return {
            "name": name,
            "reward": reward,
            "counts": details["counts"],
            "elapsed_sec": details.get("elapsed_sec"),
            "families": details["families"],
            "pooled": details.get("metrics", {}).get("pooled", {}),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    controls = [
        ("nop", None, None),
        ("standalone_bypass_target_only", CTRL2_MODEL, CTRL2_DIFF),
        ("decoupled_per_patch_no_polarity_no_drift", EXACT_ENCODE_VIEWS, CTRL3_DIFF),
        ("r0_winning_strategy_replay", EXACT_ENCODE_VIEWS, CTRL4_DIFF),
        ("strong_competent_baseline_hmm_viterbi_kalman", EXACT_ENCODE_VIEWS, CTRL5_DIFF),
    ]
    summary = []
    for name, me, de in controls:
        summary.append(run_control(name, me, de))
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved summary to", OUT_JSON)
    assert all(s["reward"] == 0.0 for s in summary), "A wrong control passed!"
    print("ALL 5 WRONG CONTROLS FAILED WITH REWARD 0.0!")

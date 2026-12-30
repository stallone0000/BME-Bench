"""Run 5 independent wrong controls against the frozen hidden verifier."""
import json
import os
import shutil
import subprocess
import tempfile

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres"
ENV_DIR = os.path.join(TASK_DIR, "environment")
TESTS_DIR = os.path.join(TASK_DIR, "tests")
OUT_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-181-ieeetbme-eegdm-learning-eeg-repres/b-controls/results"
IMAGE = "bmebench-b-bme-181-ieeetbme-eegdm-learning-eeg-repres:verify"

MARKER = "# BEGIN SUBMISSION\n"


def _patch_file(path, new_body):
    txt = open(path, "r").read()
    idx = txt.index(MARKER) + len(MARKER)
    with open(path, "w") as f:
        f.write(txt[:idx] + new_body)


# Shared exact 292-float encoder body for Controls 3, 4, 5
EXACT_ENCODER_BODY = '''    def encode_views(self, spec, views):
        P, V, C, T = views.shape
        B = spec["B"]
        basis = spec["basis"]
        D = B.shape[2]
        R = spec["artifact"].shape[3]
        W0 = np.einsum("ckd,kt->ctd", B, basis, optimize=True)
        W_del = np.zeros((4, V, C, T, D), dtype=np.float64)
        delay = spec["delay"]
        for b in range(4):
            for v in range(V):
                dl = int(delay[b, v])
                if dl == 0:
                    W_del[b, v] = W0
                elif dl > 0 and dl < T:
                    W_del[b, v, :, dl:, :] = W0[:, :T - dl, :]
                elif dl < 0 and -dl < T:
                    W_del[b, v, :, :T + dl, :] = W0[:, -dl:, :]
        active = np.stack([spec["mix"], spec["backup"]], axis=0)
        G = np.einsum("dbvce,bvetm->dbvctm", active, W_del, optimize=True)
        masks = spec["masks"]
        pattern = spec["pattern"]
        artifact = spec["artifact"]
        sigma = spec["sigma"]
        rho = spec["rho"]
        g_s = np.zeros((P, 2, 4, V, D), dtype=np.float64)
        g_u = np.zeros((P, R), dtype=np.float64)
        for m in np.unique(pattern):
            p_idx = np.where(pattern == m)[0]
            for v in range(V):
                for c in range(C):
                    idx = np.flatnonzero(masks[m, v, c])
                    if len(idx) == 0:
                        continue
                    diff = np.abs(idx[:, None] - idx[None, :])
                    cov = (sigma[v, c] ** 2) * (rho[v, c] ** diff)
                    Lc = np.linalg.cholesky(cov)
                    y = views[p_idx, v, c][:, idx].T
                    inv_y = np.linalg.solve(Lc.T, np.linalg.solve(Lc, y))
                    G_sub = G[:, :, v, c, idx, :].reshape(8, len(idx), D)
                    g_s[p_idx, :, :, v, :] += np.einsum("kim,ip->pkm", G_sub, inv_y, optimize=True).reshape(len(p_idx), 2, 4, D)
                    g_u[p_idx, :] += inv_y.T @ artifact[v, c, idx, :]
        code = np.zeros((P, 512), dtype=np.float64)
        code[:, :288] = g_s.reshape(P, 288)
        code[:, 288:292] = g_u
        return code
'''


CTRL2_MODEL = '''    def encode_views(self, spec, views):
        return np.zeros((len(views), 512), dtype=np.float64)
'''

CTRL2_DIFF = '''    def condition(self, spec, code, x, t):
        # Standalone target-only MMSE shrinkage ignoring code/views completely!
        P = len(code)
        B = spec["B"]
        C, K, D = B.shape
        q = float(self.alphas_cumprod[int(t)])
        sq = np.sqrt(q)
        omq = 1.0 - q
        somq = np.sqrt(omq)
        F = B.reshape(C * K, D)
        y_tgt = x.reshape(P, C * K) @ F
        # Prior mixture over neural regimes a
        pi_a = spec["start"].sum(axis=1)
        m = np.zeros((P, D), dtype=np.float64)
        S = np.zeros((P, D, D), dtype=np.float64)
        for p in range(P):
            ws = []
            mus = []
            Es = []
            for a in range(4):
                Pa = spec["prior"][a]
                inv_Pa = np.linalg.inv(Pa)
                Lam = inv_Pa + (q / omq) * np.eye(D)
                Sig = np.linalg.inv(Lam)
                eta = (sq / omq) * y_tgt[p]
                mu = Sig @ eta
                _, ld_p = np.linalg.slogdet(Pa)
                _, ld_l = np.linalg.slogdet(Lam)
                lw = np.log(max(pi_a[a], 1e-30)) - 0.5 * ld_p - 0.5 * ld_l + 0.5 * float(eta @ mu)
                ws.append(lw)
                mus.append(mu)
                Es.append(Sig + np.outer(mu, mu))
            ws = np.array(ws)
            ws = np.exp(ws - np.max(ws))
            ws /= ws.sum()
            mp = sum(ws[a] * mus[a] for a in range(4))
            m[p] = mp
            S[p] = sum(ws[a] * Es[a] for a in range(4)) - np.outer(mp, mp)
            S[p] = 0.5 * (S[p] + S[p].T)
        L = np.zeros((P - 1, D, D), dtype=np.float64)
        # Valid uniform countdown H (constant 1/25 satisfies H[p,i,j] <= H[p+1,i-1,j-1]!)
        H = np.full((P, 5, 5), 0.04, dtype=np.float64)
        Z_hat = (m @ F.T).reshape(P, C, K)
        eps = (x - sq * Z_hat) / somq
        return eps, (S, L, H)
'''


CTRL3_DIFF = '''    def condition(self, spec, code, x, t):
        # Decoupled myopic per-patch GMM with exact AR(1)+artifact+delay fusion, ignoring drift/clocks/monitors!
        P = len(code)
        B = spec["B"]
        basis = spec["basis"]
        C, K, D = B.shape
        T = basis.shape[1]
        V, R, ND = 3, 4, D + 4
        q = float(self.alphas_cumprod[int(t)])
        sq, omq, somq = np.sqrt(q), 1.0 - q, np.sqrt(1.0 - q)
        F = B.reshape(C * K, D)
        y_tgt = x.reshape(P, C * K) @ F
        g_s = code[:, :288].reshape(P, 2, 4, V, D)
        g_u = code[:, 288:292]

        W0 = np.einsum("ckd,kt->ctd", B, basis, optimize=True)
        W_del = np.zeros((4, V, C, T, D), dtype=np.float64)
        for b in range(4):
            for v in range(V):
                dl = int(spec["delay"][b, v])
                if dl == 0: W_del[b, v] = W0
                elif dl > 0 and dl < T: W_del[b, v, :, dl:, :] = W0[:, :T - dl, :]
                elif dl < 0 and -dl < T: W_del[b, v, :, :T + dl, :] = W0[:, -dl:, :]
        active = np.stack([spec["mix"], spec["backup"]], axis=0)
        G = np.einsum("dbvce,bvetm->dbvctm", active, W_del, optimize=True)

        used_masks = np.unique(spec["pattern"])
        Q_ss = np.zeros((4, 2, 4, V, D, D))
        Q_su = np.zeros((4, 2, 4, V, D, R))
        Q_uu = np.zeros((4, R, R))
        for m_i in used_masks:
            for v in range(V):
                for c in range(C):
                    idx = np.flatnonzero(spec["masks"][m_i, v, c])
                    if len(idx) == 0: continue
                    diff = np.abs(idx[:, None] - idx[None, :])
                    Lc = np.linalg.cholesky((spec["sigma"][v, c] ** 2) * (spec["rho"][v, c] ** diff))
                    G_sub = G[:, :, v, c, idx, :].transpose(2, 0, 1, 3).reshape(len(idx), 8 * D)
                    H_sub = spec["artifact"][v, c, idx, :]
                    W_GH = np.linalg.solve(Lc, np.concatenate([G_sub, H_sub], axis=1))
                    W_G = W_GH[:, :8 * D].reshape(len(idx), 8, D).transpose(1, 0, 2)
                    W_H = W_GH[:, 8 * D:]
                    Q_ss[m_i, :, :, v] += np.matmul(np.swapaxes(W_G, -1, -2), W_G).reshape(2, 4, D, D)
                    Q_su[m_i, :, :, v] += np.matmul(np.swapaxes(W_G, -1, -2), W_H[None, :, :]).reshape(2, 4, D, R)
                    Q_uu[m_i] += W_H.T @ W_H

        C_a = np.linalg.cholesky(spec["prior"])
        T_a = np.zeros((4, ND, ND))
        T_a[:, :D, :D] = C_a
        T_a[:, D:, D:] = np.eye(R)
        # Use average settling across age k
        settle_avg = spec["settle"].mean(axis=2)  # (2, 4, V)
        signs = np.array([1.0, -1.0])
        alpha_v = signs[None, None, :, None] * spec["gain"][None, None, None, :] * settle_avg[:, :, None, :]  # (d,b,e,v)
        color = spec["color"]

        m_out = np.zeros((P, D))
        S_out = np.zeros((P, D, D))
        for p in range(P):
            mp = spec["pattern"][p]
            J_ss = np.einsum("dbev,dbvij->bdeij", alpha_v ** 2, Q_ss[mp], optimize=True) + (q / omq) * np.eye(D)
            J_su = np.einsum("dbev,dbvir,brj->bdeij", alpha_v, Q_su[mp], color, optimize=True)
            J_uu = np.einsum("bri,rs,bsj->bij", color, Q_uu[mp], color, optimize=True)
            J_obs = np.zeros((4, 2, 2, ND, ND))
            J_obs[..., :D, :D] = J_ss
            J_obs[..., :D, D:] = J_su
            J_obs[..., D:, :D] = np.swapaxes(J_su, -1, -2)
            J_obs[..., D:, D:] = J_uu[:, None, None, :, :]
            Lam = np.eye(ND) + np.einsum("aip,bdeij,ajq->abdepq", T_a, J_obs, T_a, optimize=True)
            eta_s = np.einsum("dbev,dbvi->bdei", alpha_v, g_s[p], optimize=True) + (sq / omq) * y_tgt[p]
            eta_u = np.einsum("bri,r->bi", color, g_u[p], optimize=True)
            eta_obs = np.empty((4, 2, 2, ND))
            eta_obs[..., :D] = eta_s
            eta_obs[..., D:] = eta_u[:, None, None, :]
            eta = np.einsum("aio,bdei->abdeo", T_a, eta_obs, optimize=True)

            Lam = 0.5 * (Lam + np.swapaxes(Lam, -1, -2))
            Lc = np.linalg.cholesky(Lam)
            hld = np.sum(np.log(np.diagonal(Lc, axis1=-2, axis2=-1)), axis=-1)
            z_e = np.linalg.solve(Lc, eta[..., None])[..., 0]
            mu_h = np.linalg.solve(np.swapaxes(Lc, -1, -2), z_e[..., None])[..., 0]
            logZ = -hld + 0.5 * np.sum(z_e * z_e, axis=-1)
            # Only d=0 at p=0
            if p == 0:
                logZ[:, :, 1, :] = -1e9
            w = np.exp(logZ - np.max(logZ))
            w /= w.sum()
            inv_Lc = np.linalg.solve(Lc, np.broadcast_to(np.eye(ND), (4, 4, 2, 2, ND, ND)))
            Sig_h = np.matmul(np.swapaxes(inv_Lc, -1, -2), inv_Lc)
            mu_s = np.einsum("ami,abdei->abdem", C_a, mu_h[..., :D], optimize=True)
            Ess_h = Sig_h[..., :D, :D] + mu_h[..., :D, None] * mu_h[..., None, :D]
            Ess_s = np.einsum("ami,abdeij,anj->abdemn", C_a, Ess_h, C_a, optimize=True)
            mp_s = np.einsum("abde,abdem->m", w, mu_s)
            m_out[p] = mp_s
            Sp = np.einsum("abde,abdemn->mn", w, Ess_s) - np.outer(mp_s, mp_s)
            S_out[p] = 0.5 * (Sp + Sp.T)

        L_out = np.zeros((P - 1, D, D), dtype=np.float64)
        H_out = np.full((P, 5, 5), 0.04, dtype=np.float64)
        Z_hat = (m_out @ F.T).reshape(P, C, K)
        eps = (x - sq * Z_hat) / somq
        return eps, (S_out, L_out, H_out)
'''


# Control 4: Strong Competent Baseline A — Full exact AR(1) + artifact + drift + 1600-state semi-Markov FB + exact cross-boundary L,
# EXCEPT uses prior/unconditioned monitor probabilities (ignoring data-conditioned truncated BVN coupling of (h, U))!
CTRL4_DIFF = '''    def condition(self, spec, code, x, t):
        from scipy.special import ndtr
        P = len(code)
        B = spec["B"]
        basis = spec["basis"]
        C, K, D = B.shape
        T = basis.shape[1]
        V, R, ND = 3, 4, D + 4
        q = float(self.alphas_cumprod[int(t)])
        sq, omq, somq = np.sqrt(q), 1.0 - q, np.sqrt(1.0 - q)
        F = B.reshape(C * K, D)
        y_tgt = x.reshape(P, C * K) @ F
        g_s = code[:, :288].reshape(P, 2, 4, V, D)
        g_u = code[:, 288:292]

        W0 = np.einsum("ckd,kt->ctd", B, basis, optimize=True)
        W_del = np.zeros((4, V, C, T, D), dtype=np.float64)
        for b in range(4):
            for v in range(V):
                dl = int(spec["delay"][b, v])
                if dl == 0: W_del[b, v] = W0
                elif dl > 0 and dl < T: W_del[b, v, :, dl:, :] = W0[:, :T - dl, :]
                elif dl < 0 and -dl < T: W_del[b, v, :, :T + dl, :] = W0[:, -dl:, :]
        active = np.stack([spec["mix"], spec["backup"]], axis=0)
        G = np.einsum("dbvce,bvetm->dbvctm", active, W_del, optimize=True)

        used_masks = np.unique(spec["pattern"])
        Q_ss = np.zeros((4, 2, 4, V, D, D))
        Q_su = np.zeros((4, 2, 4, V, D, R))
        Q_uu = np.zeros((4, R, R))
        for m_i in used_masks:
            for v in range(V):
                for c in range(C):
                    idx = np.flatnonzero(spec["masks"][m_i, v, c])
                    if len(idx) == 0: continue
                    diff = np.abs(idx[:, None] - idx[None, :])
                    Lc = np.linalg.cholesky((spec["sigma"][v, c] ** 2) * (spec["rho"][v, c] ** diff))
                    G_sub = G[:, :, v, c, idx, :].transpose(2, 0, 1, 3).reshape(len(idx), 8 * D)
                    H_sub = spec["artifact"][v, c, idx, :]
                    W_GH = np.linalg.solve(Lc, np.concatenate([G_sub, H_sub], axis=1))
                    W_G = W_GH[:, :8 * D].reshape(len(idx), 8, D).transpose(1, 0, 2)
                    W_H = W_GH[:, 8 * D:]
                    Q_ss[m_i, :, :, v] += np.matmul(np.swapaxes(W_G, -1, -2), W_G).reshape(2, 4, D, D)
                    Q_su[m_i, :, :, v] += np.matmul(np.swapaxes(W_G, -1, -2), W_H[None, :, :]).reshape(2, 4, D, R)
                    Q_uu[m_i] += W_H.T @ W_H

        C_a = np.linalg.cholesky(spec["prior"])
        T_a = np.zeros((4, ND, ND))
        T_a[:, :D, :D] = C_a
        T_a[:, D:, D:] = np.eye(R)
        signs = np.array([1.0, -1.0])
        alpha_v = signs[None, None, :, None, None] * spec["gain"][None, None, None, None, :] * spec["settle"][:, :, None, :, :]
        color = spec["color"]

        J_obs_m = np.zeros((4, 4, 2, 2, 5, ND, ND))
        for m_i in used_masks:
            J_ss = np.einsum("dbekv,dbvij->bdekij", alpha_v ** 2, Q_ss[m_i], optimize=True) + (q / omq) * np.eye(D)
            J_su = np.einsum("dbekv,dbvir,brj->bdekij", alpha_v, Q_su[m_i], color, optimize=True)
            J_uu = np.einsum("bri,rs,bsj->bij", color, Q_uu[m_i], color, optimize=True)
            J_obs_m[m_i, ..., :D, :D] = J_ss
            J_obs_m[m_i, ..., :D, D:] = J_su
            J_obs_m[m_i, ..., D:, :D] = np.swapaxes(J_su, -1, -2)
            J_obs_m[m_i, ..., D:, D:] = J_uu[:, None, None, None, :, :]
        J_h_m = np.einsum("aip,mbdekij,ajq->mabdekpq", T_a, J_obs_m, T_a, optimize=True)

        eta_s = np.einsum("dbekv,pdbvi->pbdeki", alpha_v, g_s, optimize=True) + (sq / omq) * y_tgt[:, None, None, None, None, :]
        eta_u = np.einsum("bri,pr->pbi", color, g_u, optimize=True)
        eta_obs = np.empty((P, 4, 2, 2, 5, ND))
        eta_obs[..., :D] = eta_s
        eta_obs[..., D:] = eta_u[:, :, None, None, None, :]
        eta_h = np.einsum("aio,pbdeki->pabdeko", T_a, eta_obs, optimize=True)

        drift = spec["drift"]
        I16 = np.eye(ND)
        Q_inv = np.empty((4, 4, 4, ND, ND))
        logdet_Q = np.empty((4, 4, 4))
        for a in range(4):
            for b in range(4):
                for k in range(4):
                    A = drift[a, b, k]
                    Qk = 0.5 * ((I16 - A @ A.T) + (I16 - A @ A.T).T)
                    Lc = np.linalg.cholesky(Qk)
                    logdet_Q[a, b, k] = 2.0 * np.sum(np.log(np.diag(Lc)))
                    invLc = np.linalg.solve(Lc, I16)
                    Q_inv[a, b, k] = invLc.T @ invLc

        Lam_prior, half_ld_prior = {}, {}
        for n in range(1, min(5, P) + 1):
            dim = ND * n
            Lp = np.zeros((4, 4, dim, dim))
            hld = np.zeros((4, 4))
            for a in range(4):
                for b in range(4):
                    Lp[a, b, :ND, :ND] = I16
                    for k in range(n - 1):
                        A = drift[a, b, k]; Qi = Q_inv[a, b, k]
                        s0, s1 = k * ND, (k + 1) * ND
                        Lp[a, b, s0:s0 + ND, s0:s0 + ND] += A.T @ Qi @ A
                        Lp[a, b, s1:s1 + ND, s1:s1 + ND] += Qi
                        off = -A.T @ Qi
                        Lp[a, b, s0:s0 + ND, s1:s1 + ND] = off
                        Lp[a, b, s1:s1 + ND, s0:s0 + ND] = off.T
                        hld[a, b] -= 0.5 * logdet_Q[a, b, k]
            Lam_prior[n] = Lp; half_ld_prior[n] = hld

        # APPROXIMATION: Use marginal unconditioned monitor probabilities (independent of h!) instead of data-conditioned truncated BVN!
        P_prior_wt = {}
        for n in range(1, min(5, P) + 1):
            pw = np.empty((4, 4, 2, 2))
            for a in range(4):
                for b in range(4):
                    M = np.hstack([spec["monitor"][a, b, k] for k in range(n)]) / np.sqrt(n)
                    Sig_p = np.linalg.inv(Lam_prior[n][a, b])
                    Sig_U = M @ Sig_p @ M.T + spec["jitter"][a, b]
                    p0 = float(ndtr(-spec["threshold"][a, b, 0] / np.sqrt(Sig_U[0, 0])))
                    p1 = float(ndtr(-spec["threshold"][a, b, 1] / np.sqrt(Sig_U[1, 1])))
                    raw = np.array([[(1 - p0) * (1 - p1), (1 - p0) * p1], [p0 * (1 - p1), p0 * p1]])
                    pw[a, b] = 0.98 * raw + 0.005
            P_prior_wt[n] = pw

        ep_data = {}
        for r in range(P):
            for n in range(1, min(5, P - r) + 1):
                dim = ND * n
                Lam = np.broadcast_to(Lam_prior[n][:, :, None, None, :, :], (4, 4, 2, 2, dim, dim)).copy()
                eta = np.empty((4, 4, 2, 2, dim))
                for k in range(n):
                    p = r + k; mp = spec["pattern"][p]; sl = slice(k * ND, (k + 1) * ND)
                    Lam[:, :, :, :, sl, sl] += J_h_m[mp, :, :, :, :, k]
                    eta[:, :, :, :, sl] = eta_h[p, :, :, :, :, k]
                Lam = 0.5 * (Lam + np.swapaxes(Lam, -1, -2))
                Lc = np.linalg.cholesky(Lam)
                hld = np.sum(np.log(np.diagonal(Lc, axis1=-2, axis2=-1)), axis=-1)
                ze = np.linalg.solve(Lc, eta[..., None])[..., 0]
                mu_h = np.linalg.solve(np.swapaxes(Lc, -1, -2), ze[..., None])[..., 0]
                logZ = half_ld_prior[n][:, :, None, None] - hld + 0.5 * np.sum(ze * ze, axis=-1)
                inv_Lc = np.linalg.solve(Lc, np.broadcast_to(np.eye(dim), (4, 4, 2, 2, dim, dim)))
                Sig_h = np.matmul(np.swapaxes(inv_Lc, -1, -2), inv_Lc)
                mu_blk = mu_h.reshape(4, 4, 2, 2, n, ND)[..., :D]
                Sig_blk = Sig_h.reshape(4, 4, 2, 2, n, ND, n, ND)
                Sig_diag = np.stack([Sig_blk[..., k, :D, k, :D] for k in range(n)], axis=4)
                Ehh_diag = Sig_diag + mu_blk[..., :, None] * mu_blk[..., None, :]
                if n > 1:
                    Sig_off = np.stack([Sig_blk[..., k, :D, k + 1, :D] for k in range(n - 1)], axis=4)
                    Ehh_off = Sig_off + mu_blk[..., :-1, :, None] * mu_blk[..., 1:, None, :]
                else:
                    Ehh_off = np.zeros((4, 4, 2, 2, 0, D, D))
                ep_data[(r, n)] = dict(logZ=logZ, mu=mu_blk, Ehh_diag=Ehh_diag, Ehh_off=Ehh_off)

        patch_shift = np.array([float(np.max(ep_data[(p, 1)]["logZ"])) for p in range(P)])
        cum_shift = np.concatenate([[0.0], np.cumsum(patch_shift)])

        jump, duration, flip = spec["jump"], spec["duration"], spec["flip"]
        TA = np.einsum("abA,AbL->abAL", jump[0], duration[0], optimize=True)
        TB = np.einsum("baB,BaL->abBL", jump[1], duration[1], optimize=True)
        TB0 = TB * (1.0 - flip)[:, :, :, None]
        TB1 = TB * flip[:, :, :, None]
        M_ed_0 = np.zeros((2, 2, 2, 2, 2, 2))
        M_ed_1 = np.zeros((2, 2, 2, 2, 2, 2))
        for d in (0, 1):
            for e in (0, 1):
                for w0 in (0, 1):
                    for w1 in (0, 1):
                        M_ed_0[d, e, w0, w1, max(d, w1), (e + w0) % 2] = 1.0
                        M_ed_1[d, e, w0, w1, max(d, w1), (e + w0 + 1) % 2] = 1.0

        L_ep, Z_term = {}, {}
        for (r, n), dat in ep_data.items():
            zs = np.exp(dat["logZ"] - (cum_shift[r + n] - cum_shift[r]))
            if r + n == P:
                Z_term[(r, n)] = zs
            else:
                L_ep[(r, n)] = zs[..., None, None] * P_prior_wt[n][:, :, None, None, :, :]

        alpha = np.zeros((P, 4, 4, 5, 5, 2, 2))
        alpha[0, :, :, :, :, 0, :] = (
            spec["start"][:, :, None, None, None]
            * duration[0, :, :, :, None, None]
            * duration[1].transpose(1, 0, 2)[:, :, None, :, None]
            * spec["relay"][:, :, None, None, :]
        )
        alpha_s = np.zeros((P, 4, 4, 5, 5, 2, 2, D))
        for r in range(P - 1):
            for n in range(1, min(5, P - 1 - r) + 1):
                t_next = r + n; ar = alpha[r]; L_rn = L_ep[(r, n)]
                L0 = np.einsum("abdeuv,deuvDE->abdeDE", L_rn, M_ed_0, optimize=True)
                L1 = np.einsum("abdeuv,deuvDE->abdeDE", L_rn, M_ed_1, optimize=True)
                mu_last = np.einsum("amk,abdek->abdem", C_a, ep_data[(r, n)]["mu"][..., -1, :], optimize=True)
                Ls0 = L0[..., None] * mu_last[:, :, :, :, None, None, :]
                Ls1 = L1[..., None] * mu_last[:, :, :, :, None, None, :]
                if n < 5:
                    tmp = np.einsum("abjde,abdeDE->abjDE", ar[:, :, n - 1, n:, :, :], L0, optimize=True)
                    alpha[t_next, :, :, :, :5 - n, :, :] += np.einsum("abjDE,abAi->AbijDE", tmp, TA, optimize=True)
                    tmp_s = np.einsum("abjde,abdeDEm->abjDEm", ar[:, :, n - 1, n:, :, :], Ls0, optimize=True)
                    alpha_s[t_next, :, :, :, :5 - n, :, :, :] += np.einsum("abjDEm,abAi->AbijDEm", tmp_s, TA, optimize=True)
                    a_nb = ar[:, :, n:, n - 1, :, :]
                    alpha[t_next, :, :, :5 - n, :, :, :] += (
                        np.einsum("abide,abdeDE,abBj->aBijDE", a_nb, L0, TB0, optimize=True)
                        + np.einsum("abide,abdeDE,abBj->aBijDE", a_nb, L1, TB1, optimize=True)
                    )
                    alpha_s[t_next, :, :, :5 - n, :, :, :, :] += (
                        np.einsum("abide,abdeDEm,abBj->aBijDEm", a_nb, Ls0, TB0, optimize=True)
                        + np.einsum("abide,abdeDEm,abBj->aBijDEm", a_nb, Ls1, TB1, optimize=True)
                    )
                a_ab = ar[:, :, n - 1, n - 1, :, :]
                Z0 = np.einsum("abde,abdeDE,abBj->abBjDE", a_ab, L0, TB0, optimize=True) + np.einsum("abde,abdeDE,abBj->abBjDE", a_ab, L1, TB1, optimize=True)
                alpha[t_next] += np.einsum("abBjDE,abAi->ABijDE", Z0, TA, optimize=True)
                Z0s = np.einsum("abde,abdeDEm,abBj->abBjDEm", a_ab, Ls0, TB0, optimize=True) + np.einsum("abde,abdeDEm,abBj->abBjDEm", a_ab, Ls1, TB1, optimize=True)
                alpha_s[t_next] += np.einsum("abBjDEm,abAi->ABijDEm", Z0s, TA, optimize=True)

        beta = np.zeros((P, 4, 4, 5, 5, 2, 2))
        beta_s = np.zeros((P, 4, 4, 5, 5, 2, 2, D))
        W_ep = {}
        for r in range(P - 1, -1, -1):
            n_rem = P - r
            if n_rem <= 5:
                zt = Z_term[(r, n_rem)]
                beta[r, :, :, n_rem - 1:, n_rem - 1:, :, :] = zt[:, :, None, None, :, :]
                mu0_s = np.einsum("amk,abdek->abdem", C_a, ep_data[(r, n_rem)]["mu"][..., 0, :], optimize=True)
                beta_s[r, :, :, n_rem - 1:, n_rem - 1:, :, :, :] = (zt[..., None] * mu0_s)[:, :, None, None, :, :, :]
            for n in range(1, min(5, P - 1 - r) + 1):
                t_next = r + n; bt = beta[t_next]; L_rn = L_ep[(r, n)]
                mu0_s = np.einsum("amk,abdek->abdem", C_a, ep_data[(r, n)]["mu"][..., 0, :], optimize=True)
                L0 = np.einsum("abdeuv,deuvDE->abdeDE", L_rn, M_ed_0, optimize=True)
                L1 = np.einsum("abdeuv,deuvDE->abdeDE", L_rn, M_ed_1, optimize=True)
                if n < 5:
                    fut_na = np.einsum("abAi,AbijDE->abjDE", TA, bt[:, :, :, :5 - n, :, :], optimize=True)
                    b_na = np.einsum("abjDE,abdeDE->abjde", fut_na, L0, optimize=True)
                    beta[r, :, :, n - 1, n:, :, :] = b_na
                    beta_s[r, :, :, n - 1, n:, :, :, :] = b_na[..., None] * mu0_s[:, :, None, :, :, :]
                    fut_nb0 = np.einsum("abBj,aBijDE->abiDE", TB0, bt[:, :, :5 - n, :, :, :], optimize=True)
                    fut_nb1 = np.einsum("abBj,aBijDE->abiDE", TB1, bt[:, :, :5 - n, :, :, :], optimize=True)
                    b_nb = np.einsum("abiDE,abdeDE->abide", fut_nb0, L0, optimize=True) + np.einsum("abiDE,abdeDE->abide", fut_nb1, L1, optimize=True)
                    beta[r, :, :, n:, n - 1, :, :] = b_nb
                    beta_s[r, :, :, n:, n - 1, :, :, :] = b_nb[..., None] * mu0_s[:, :, None, :, :, :]
                tmp_A = np.einsum("abAi,ABijDE->abBjDE", TA, bt, optimize=True)
                fut_ab0 = np.einsum("abBj,abBjDE->abDE", TB0, tmp_A, optimize=True)
                fut_ab1 = np.einsum("abBj,abBjDE->abDE", TB1, tmp_A, optimize=True)
                b_ab = np.einsum("abDE,abdeDE->abde", fut_ab0, L0, optimize=True) + np.einsum("abDE,abdeDE->abde", fut_ab1, L1, optimize=True)
                beta[r, :, :, n - 1, n - 1, :, :] = b_ab
                beta_s[r, :, :, n - 1, n - 1, :, :, :] = b_ab[..., None] * mu0_s
                w = alpha[r, :, :, n - 1, n - 1, :, :] * b_ab
                if n < 5:
                    w = w + np.sum(alpha[r, :, :, n - 1, n:, :, :] * b_na, axis=2)
                    w = w + np.sum(alpha[r, :, :, n:, n - 1, :, :] * b_nb, axis=2)
                W_ep[(r, n)] = w

        Z_total = float(np.sum(alpha[0] * beta[0]))
        for r in range(max(0, P - 5), P):
            n_rem = P - r
            W_ep[(r, n_rem)] = np.sum(alpha[r, :, :, n_rem - 1:, n_rem - 1:, :, :], axis=(2, 3)) * Z_term[(r, n_rem)]

        H = np.zeros((P, 5, 5))
        for r in range(P):
            post_r = np.sum(alpha[r] * beta[r], axis=(0, 1, 4, 5)) / Z_total
            for la in range(5):
                for lb in range(5):
                    w = post_r[la, lb]
                    if w == 0.0: continue
                    for k in range(min(la + 1, lb + 1, P - r)):
                        H[r + k, la - k, lb - k] += w

        m = np.zeros((P, D)); E_ss = np.zeros((P, D, D)); E_lag = np.zeros((P - 1, D, D))
        for (r, n), dat in ep_data.items():
            W = W_ep[(r, n)] / Z_total
            mu_a = np.einsum("abde,abdekm->akm", W, dat["mu"], optimize=True)
            diag_a = np.einsum("abde,abdekij->akij", W, dat["Ehh_diag"], optimize=True)
            m[r:r + n] += np.einsum("ami,aki->km", C_a, mu_a, optimize=True)
            E_ss[r:r + n] += np.einsum("ami,akij,anj->kmn", C_a, diag_a, C_a, optimize=True)
            if n > 1:
                off_a = np.einsum("abde,abdekij->akij", W, dat["Ehh_off"], optimize=True)
                E_lag[r:r + n - 1] += np.einsum("ami,akij,anj->kmn", C_a, off_a, C_a, optimize=True)
        for t_b in range(1, P):
            E_lag[t_b - 1] += np.einsum("abijdem,abijden->mn", alpha_s[t_b], beta_s[t_b], optimize=True) / Z_total

        S = E_ss - m[:, :, None] * m[:, None, :]
        S = 0.5 * (S + np.swapaxes(S, -1, -2))
        L = E_lag - m[:-1, :, None] * m[1:, None, :]
        Z_hat = (m @ F.T).reshape(P, C, K)
        eps = (x - sq * Z_hat) / somq
        return eps, (S, L, H)
'''


# Control 5: Strong Competent Baseline B — Viterbi/MAP discrete path + exact Kalman smoother on MAP path!
CTRL5_DIFF = '''    def condition(self, spec, code, x, t):
        # Classic strong engineering baseline: exact AR(1)+artifact+drift+monitor log-likelihoods,
        # Viterbi MAP discrete episode path, and exact Kalman smoother on the MAP trajectory!
        from scipy.special import ndtr
        P = len(code)
        B = spec["B"]
        basis = spec["basis"]
        C, K, D = B.shape
        T = basis.shape[1]
        V, R, ND = 3, 4, D + 4
        q = float(self.alphas_cumprod[int(t)])
        sq, omq, somq = np.sqrt(q), 1.0 - q, np.sqrt(1.0 - q)
        F = B.reshape(C * K, D)
        y_tgt = x.reshape(P, C * K) @ F
        g_s = code[:, :288].reshape(P, 2, 4, V, D)
        g_u = code[:, 288:292]

        W0 = np.einsum("ckd,kt->ctd", B, basis, optimize=True)
        W_del = np.zeros((4, V, C, T, D), dtype=np.float64)
        for b in range(4):
            for v in range(V):
                dl = int(spec["delay"][b, v])
                if dl == 0: W_del[b, v] = W0
                elif dl > 0 and dl < T: W_del[b, v, :, dl:, :] = W0[:, :T - dl, :]
                elif dl < 0 and -dl < T: W_del[b, v, :, :T + dl, :] = W0[:, -dl:, :]
        active = np.stack([spec["mix"], spec["backup"]], axis=0)
        G = np.einsum("dbvce,bvetm->dbvctm", active, W_del, optimize=True)

        used_masks = np.unique(spec["pattern"])
        Q_ss = np.zeros((4, 2, 4, V, D, D))
        Q_su = np.zeros((4, 2, 4, V, D, R))
        Q_uu = np.zeros((4, R, R))
        for m_i in used_masks:
            for v in range(V):
                for c in range(C):
                    idx = np.flatnonzero(spec["masks"][m_i, v, c])
                    if len(idx) == 0: continue
                    diff = np.abs(idx[:, None] - idx[None, :])
                    Lc = np.linalg.cholesky((spec["sigma"][v, c] ** 2) * (spec["rho"][v, c] ** diff))
                    G_sub = G[:, :, v, c, idx, :].transpose(2, 0, 1, 3).reshape(len(idx), 8 * D)
                    H_sub = spec["artifact"][v, c, idx, :]
                    W_GH = np.linalg.solve(Lc, np.concatenate([G_sub, H_sub], axis=1))
                    W_G = W_GH[:, :8 * D].reshape(len(idx), 8, D).transpose(1, 0, 2)
                    W_H = W_GH[:, 8 * D:]
                    Q_ss[m_i, :, :, v] += np.matmul(np.swapaxes(W_G, -1, -2), W_G).reshape(2, 4, D, D)
                    Q_su[m_i, :, :, v] += np.matmul(np.swapaxes(W_G, -1, -2), W_H[None, :, :]).reshape(2, 4, D, R)
                    Q_uu[m_i] += W_H.T @ W_H

        C_a = np.linalg.cholesky(spec["prior"])
        T_a = np.zeros((4, ND, ND))
        T_a[:, :D, :D] = C_a
        T_a[:, D:, D:] = np.eye(R)
        signs = np.array([1.0, -1.0])
        alpha_v = signs[None, None, :, None, None] * spec["gain"][None, None, None, None, :] * spec["settle"][:, :, None, :, :]
        color = spec["color"]

        J_obs_m = np.zeros((4, 4, 2, 2, 5, ND, ND))
        for m_i in used_masks:
            J_ss = np.einsum("dbekv,dbvij->bdekij", alpha_v ** 2, Q_ss[m_i], optimize=True) + (q / omq) * np.eye(D)
            J_su = np.einsum("dbekv,dbvir,brj->bdekij", alpha_v, Q_su[m_i], color, optimize=True)
            J_uu = np.einsum("bri,rs,bsj->bij", color, Q_uu[m_i], color, optimize=True)
            J_obs_m[m_i, ..., :D, :D] = J_ss
            J_obs_m[m_i, ..., :D, D:] = J_su
            J_obs_m[m_i, ..., D:, :D] = np.swapaxes(J_su, -1, -2)
            J_obs_m[m_i, ..., D:, D:] = J_uu[:, None, None, None, :, :]
        J_h_m = np.einsum("aip,mbdekij,ajq->mabdekpq", T_a, J_obs_m, T_a, optimize=True)

        eta_s = np.einsum("dbekv,pdbvi->pbdeki", alpha_v, g_s, optimize=True) + (sq / omq) * y_tgt[:, None, None, None, None, :]
        eta_u = np.einsum("bri,pr->pbi", color, g_u, optimize=True)
        eta_obs = np.empty((P, 4, 2, 2, 5, ND))
        eta_obs[..., :D] = eta_s
        eta_obs[..., D:] = eta_u[:, :, None, None, None, :]
        eta_h = np.einsum("aio,pbdeki->pabdeko", T_a, eta_obs, optimize=True)

        drift = spec["drift"]
        I16 = np.eye(ND)
        Q_inv = np.empty((4, 4, 4, ND, ND))
        logdet_Q = np.empty((4, 4, 4))
        for a in range(4):
            for b in range(4):
                for k in range(4):
                    A = drift[a, b, k]
                    Qk = 0.5 * ((I16 - A @ A.T) + (I16 - A @ A.T).T)
                    Lc = np.linalg.cholesky(Qk)
                    logdet_Q[a, b, k] = 2.0 * np.sum(np.log(np.diag(Lc)))
                    invLc = np.linalg.solve(Lc, I16)
                    Q_inv[a, b, k] = invLc.T @ invLc

        Lam_prior, half_ld_prior = {}, {}
        for n in range(1, min(5, P) + 1):
            dim = ND * n
            Lp = np.zeros((4, 4, dim, dim))
            hld = np.zeros((4, 4))
            for a in range(4):
                for b in range(4):
                    Lp[a, b, :ND, :ND] = I16
                    for k in range(n - 1):
                        A = drift[a, b, k]; Qi = Q_inv[a, b, k]
                        s0, s1 = k * ND, (k + 1) * ND
                        Lp[a, b, s0:s0 + ND, s0:s0 + ND] += A.T @ Qi @ A
                        Lp[a, b, s1:s1 + ND, s1:s1 + ND] += Qi
                        off = -A.T @ Qi
                        Lp[a, b, s0:s0 + ND, s1:s1 + ND] = off
                        Lp[a, b, s1:s1 + ND, s0:s0 + ND] = off.T
                        hld[a, b] -= 0.5 * logdet_Q[a, b, k]
            Lam_prior[n] = Lp; half_ld_prior[n] = hld

        # Episode Gaussian solve + data-aware marginal monitor probs
        ep_data = {}
        for r in range(P):
            for n in range(1, min(5, P - r) + 1):
                dim = ND * n
                Lam = np.broadcast_to(Lam_prior[n][:, :, None, None, :, :], (4, 4, 2, 2, dim, dim)).copy()
                eta = np.empty((4, 4, 2, 2, dim))
                for k in range(n):
                    p = r + k; mp = spec["pattern"][p]; sl = slice(k * ND, (k + 1) * ND)
                    Lam[:, :, :, :, sl, sl] += J_h_m[mp, :, :, :, :, k]
                    eta[:, :, :, :, sl] = eta_h[p, :, :, :, :, k]
                Lam = 0.5 * (Lam + np.swapaxes(Lam, -1, -2))
                Lc = np.linalg.cholesky(Lam)
                hld = np.sum(np.log(np.diagonal(Lc, axis1=-2, axis2=-1)), axis=-1)
                ze = np.linalg.solve(Lc, eta[..., None])[..., 0]
                mu_h = np.linalg.solve(np.swapaxes(Lc, -1, -2), ze[..., None])[..., 0]
                logZ = half_ld_prior[n][:, :, None, None] - hld + 0.5 * np.sum(ze * ze, axis=-1)
                inv_Lc = np.linalg.solve(Lc, np.broadcast_to(np.eye(dim), (4, 4, 2, 2, dim, dim)))
                Sig_h = np.matmul(np.swapaxes(inv_Lc, -1, -2), inv_Lc)
                if r + n < P:
                    M = spec["monitor"][:, :, :n, :, :].transpose(0, 1, 3, 2, 4).reshape(4, 4, 2, dim) / np.sqrt(n)
                    M_b = M[:, :, None, None, :, :]
                    mu_U = np.matmul(M_b, mu_h[..., None])[..., 0]
                    Sig_U = np.matmul(M_b, np.matmul(Sig_h, np.swapaxes(M_b, -1, -2))) + spec["jitter"][:, :, None, None, :, :]
                    p0 = ndtr((mu_U[..., 0] - spec["threshold"][:, :, None, None, 0]) / np.sqrt(Sig_U[..., 0, 0]))
                    p1 = ndtr((mu_U[..., 1] - spec["threshold"][:, :, None, None, 1]) / np.sqrt(Sig_U[..., 1, 1]))
                    P_wt = np.empty((4, 4, 2, 2, 2, 2))
                    P_wt[..., 0, 0] = 0.98 * (1 - p0) * (1 - p1) + 0.005
                    P_wt[..., 0, 1] = 0.98 * (1 - p0) * p1 + 0.005
                    P_wt[..., 1, 0] = 0.98 * p0 * (1 - p1) + 0.005
                    P_wt[..., 1, 1] = 0.98 * p0 * p1 + 0.005
                else:
                    P_wt = None
                ep_data[(r, n)] = dict(logZ=logZ, mu_h=mu_h, Sig_h=Sig_h, P_wt=P_wt)

        # Viterbi DP over (r, a, b, d, e) with episode length n in 1..5
        # Simplified MAP segmentation over (a, b, d, e) with marginal duration prior
        jump, duration, flip = spec["jump"], spec["duration"], spec["flip"]
        dp = np.full((P + 1, 4, 4, 2, 2), -1e30)
        back = {}
        # Initial r=0, d=0
        for a in range(4):
            for b in range(4):
                for e in (0, 1):
                    p0 = spec["start"][a, b] * spec["relay"][a, b, e]
                    if p0 > 0:
                        dp[0, a, b, 0, e] = np.log(p0)

        for r in range(P):
            for a in range(4):
                for b in range(4):
                    for d in (0, 1):
                        for e in (0, 1):
                            sc0 = dp[r, a, b, d, e]
                            if sc0 < -1e20:
                                continue
                            for n in range(1, min(5, P - r) + 1):
                                dat = ep_data[(r, n)]
                                # Approx length prior P(min(la,lb)=n)
                                pa_eq = duration[0, a, b, n - 1]
                                pb_eq = duration[1, b, a, n - 1]
                                pa_ge = duration[0, a, b, n - 1:].sum()
                                pb_ge = duration[1, b, a, n - 1:].sum()
                                if r + n == P:
                                    plen = pa_ge * pb_ge
                                    if plen <= 0: continue
                                    sc = sc0 + float(dat["logZ"][a, b, d, e]) + np.log(plen)
                                    if sc > dp[P, a, b, d, e]:
                                        dp[P, a, b, d, e] = sc
                                        back[(P, a, b, d, e)] = (r, n, a, b, d, e)
                                else:
                                    plen = pa_eq * pb_ge + pb_eq * pa_ge - pa_eq * pb_eq
                                    if plen <= 0: continue
                                    base = sc0 + float(dat["logZ"][a, b, d, e]) + np.log(plen)
                                    pw = dat["P_wt"][a, b, d, e]
                                    # Pick best transition to (an, bn, dn, en)
                                    for an in range(4):
                                        pa_tr = (pa_eq * jump[0, a, b, an] if an != a else pa_eq * jump[0, a, b, a] + (pa_ge - pa_eq))
                                        if pa_tr <= 0: continue
                                        for bn in range(4):
                                            pb_tr = (pb_eq * jump[1, b, a, bn] if bn != b else pb_eq * jump[1, b, a, b] + (pb_ge - pb_eq))
                                            if pb_tr <= 0: continue
                                            pf = flip[a, b, bn] if pb_eq > 0 else 0.0
                                            for dn in range(d, 2):
                                                for en in (0, 1):
                                                    p_ed = 0.0
                                                    for w0 in (0, 1):
                                                        for w1 in (0, 1):
                                                            if max(d, w1) != dn: continue
                                                            if (e + w0) % 2 == en: p_ed += pw[w0, w1] * (1.0 - pf)
                                                            if (e + w0 + 1) % 2 == en: p_ed += pw[w0, w1] * pf
                                                    if p_ed <= 0: continue
                                                    sc = base + np.log(pa_tr * pb_tr * p_ed)
                                                    if sc > dp[r + n, an, bn, dn, en]:
                                                        dp[r + n, an, bn, dn, en] = sc
                                                        back[(r + n, an, bn, dn, en)] = (r, n, a, b, d, e)

        # Backtrack MAP episode sequence
        best_end = np.unravel_index(int(np.argmax(dp[P])), (4, 4, 2, 2))
        cur = (P,) + best_end
        segs = []
        while cur[0] > 0:
            r, n, a, b, d, e = back[cur]
            segs.append((r, n, a, b, d, e))
            cur = (r, a, b, d, e)
        segs.reverse()

        m = np.zeros((P, D))
        S = np.zeros((P, D, D))
        L = np.zeros((P - 1, D, D))
        H = np.zeros((P, 5, 5))
        for (r, n, a, b, d, e) in segs:
            dat = ep_data[(r, n)]
            mu_h = dat["mu_h"][a, b, d, e].reshape(n, ND)[:, :D]
            Sig_h = dat["Sig_h"][a, b, d, e].reshape(n, ND, n, ND)
            Ca = C_a[a]
            for k in range(n):
                m[r + k] = Ca @ mu_h[k]
                Sk = Ca @ Sig_h[k, :D, k, :D] @ Ca.T
                S[r + k] = 0.5 * (Sk + Sk.T)
                rem = n - k - 1
                H[r + k, rem, rem] = 1.0
            for k in range(n - 1):
                L[r + k] = Ca @ Sig_h[k, :D, k + 1, :D] @ Ca.T

        Z_hat = (m @ F.T).reshape(P, C, K)
        eps = (x - sq * Z_hat) / somq
        return eps, (S, L, H)
'''


CONTROLS = [
    ("ctrl1_nop", None, None),
    ("ctrl2_standalone_bypass", CTRL2_MODEL, CTRL2_DIFF),
    ("ctrl3_decoupled_myopic_patch", EXACT_ENCODER_BODY, CTRL3_DIFF),
    ("ctrl4_strong_no_monitor", EXACT_ENCODER_BODY, CTRL4_DIFF),
    ("ctrl5_strong_viterbi_map_kalman", EXACT_ENCODER_BODY, CTRL5_DIFF),
]


def run_control(name, model_body, diff_body):
    os.makedirs(OUT_DIR, exist_ok=True)
    work = tempfile.mkdtemp(prefix=f"bctrl_{name}_")
    logs = tempfile.mkdtemp(prefix=f"blogs_{name}_")
    try:
        ws = os.path.join(work, "workspace")
        shutil.copytree(ENV_DIR, ws)
        if model_body is not None:
            _patch_file(os.path.join(ws, "model.py"), model_body)
        if diff_body is not None:
            _patch_file(os.path.join(ws, "gaussian_diffusion.py"), diff_body)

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
            "bash", "/tests/test.sh",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        reward = float(open(os.path.join(logs, "reward.txt")).read().strip())
        rj = json.load(open(os.path.join(logs, "results.json")))
        with open(os.path.join(OUT_DIR, f"{name}.json"), "w") as f:
            json.dump(rj, f, indent=2)
        c = rj["counts"]
        fams_failed = [k for k, v in rj["families"].items() if v["fail"] > 0]
        pooled = rj.get("metrics", {}).get("pooled", {})
        print(f"=== {name}: reward={reward} pass={c['pass']}/{c['total']} fail={c['fail']} elapsed={rj.get('metrics',{}).get('elapsed_sec','?')}s ===")
        print(f"    Failed families ({len(fams_failed)}): {fams_failed}")
        if pooled:
            print("    Pooled:", " ".join(f"{k}={v:.4f}" for k, v in pooled.items()))
        return name, reward, c, fams_failed, pooled
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(logs, ignore_errors=True)


def main():
    summary = []
    for name, mb, db in CONTROLS:
        summary.append(run_control(name, mb, db))
    print("\nSUMMARY:")
    for name, rew, c, ff, pooled in summary:
        print(f"  {name:34s} reward={rew} pass={c['pass']:2d}/{c['total']:2d} failed_fams={len(ff)}")


if __name__ == "__main__":
    main()

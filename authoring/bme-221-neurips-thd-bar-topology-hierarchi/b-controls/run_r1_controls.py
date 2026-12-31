"""Run all Round 1 discrimination controls + independent blind reference against frozen /tests/test.sh."""

import json
import os
import shutil
import subprocess
import tempfile
import time

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-221-neurips-thd-bar-topology-hierarchi"
ENV_DIR = os.path.join(TASK_DIR, "environment")
TESTS_DIR = os.path.join(TASK_DIR, "tests")
AUTH_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-221-neurips-thd-bar-topology-hierarchi"
OUT_DIR = os.path.join(AUTH_DIR, "b-controls", "r1_results")
IMAGE = "bmebench-b-bme-221-neurips-thd-bar-topology-hierarchi:verify"

FIXED_PREFIX = open(os.path.join(ENV_DIR, "model", "norm_ms_quantizer.py"), "rb").read()
MARKER = b"    # Editable streaming encoder\n"
PREFIX_BYTES = FIXED_PREFIX[: FIXED_PREFIX.index(MARKER) + len(MARKER)]

CTRL2_BYPASS = '''import numpy as np

class NormMSVectorQuantizer:
    """Standalone bypass ignoring torch.nn.Module and fixed prefix."""
    def __call__(self, frame):
        P = np.full((142, 5), 0.2, dtype=np.float64)
        A = np.zeros((90, 3), dtype=np.float64)
        return P, A
'''

CTRL3_DECOUPLED_NAIVE = '''    def _ensure_tree(self):
        import numpy as np
        if hasattr(self, "_ready"):
            return
        levels = [ms_ch_dict[f"ch_lst_scale{i}"] for i in range(5)]
        self._name_to_idx = {n: i for i, n in enumerate(standard_1020)}
        node_scale, node_groups = [], []
        for s, lvl in enumerate(levels):
            for g in lvl:
                node_scale.append(s)
                node_groups.append(g)
        parents = [-1]
        for v in range(1, 142):
            s = node_scale[v]
            gset = set(node_groups[v])
            for p in range(142):
                if node_scale[p] == s - 1 and gset.issubset(set(node_groups[p])):
                    parents.append(p)
                    break
        self._parents = parents
        self._anc = np.zeros((90, 5), dtype=np.int64)
        for c in range(90):
            v4 = 52 + c
            v3 = parents[v4]
            v2 = parents[v3]
            v1 = parents[v2]
            self._anc[c] = [0, v1, v2, v3, v4]
        self._ready = True

    def forward(self, frame):
        import numpy as np
        self._ensure_tree()
        book = frame["book"]
        kernels = frame["kernels"]
        bank = frame["bank"]
        eeg = frame["eeg"]
        names = frame["names"]
        sigma = frame["sigma"]
        global_p = frame["global_p"]
        zone_p = frame["zone_p"]
        local_p = frame["local_p"]

        # Naive static/myopic OLS ignoring aux interference, impulses, pickup switching, and temporal state
        P = np.zeros((142, 5), dtype=np.float64)
        P[0] = global_p[0]
        for k in range(3):
            P[1 + k] = P[0] @ zone_p[k, :, 0, :]
        for v in range(4, 142):
            P[v] = P[self._parents[v]] @ local_p[v - 4]

        # Simple per-leaf OLS match ignoring aux and impulses
        contribs = np.stack([0.5 * (book + book @ kernels[s].T) for s in range(5)], axis=0)
        if len(names) > 0:
            y_coef = (eeg @ bank.T) / 100.0
            for i, nm in enumerate(names):
                c = self._name_to_idx[nm]
                v4 = 52 + c
                # Expected coarse contribution from prior
                c_coarse = sum(P[self._anc[c, s]] @ contribs[s] for s in range(4))
                res = y_coef[i] - c_coarse
                diff = contribs[4] - res[None, :]
                s2 = np.maximum(sigma[i] ** 2, 0.25)
                ll = -0.5 * np.sum((diff ** 2) / s2[None, :], axis=1) + np.log(np.maximum(P[v4], 1e-12))
                ll -= np.max(ll)
                pr = np.exp(ll)
                P[v4] = pr / pr.sum()

        P = np.clip(P, 0.0, 1.0)
        P /= P.sum(axis=1, keepdims=True)
        # Naive A = ||D|| (satisfies physical lower/upper bounds but ignores Jensen gap)
        D = self.decode(P[None, :, :], book, kernels)[0]
        A = np.sqrt(D[:, 0::2] ** 2 + D[:, 1::2] ** 2)
        A = np.clip(A, 0.0, 100.0)
        return P.copy(), A.copy()
'''

CTRL4_STRONG = '''    def _init_meta(self, book, kernels):
        import numpy as np
        if not hasattr(self, "_meta_done"):
            levels = [ms_ch_dict[f"ch_lst_scale{i}"] for i in range(5)]
            self._name_to_idx = {n: i for i, n in enumerate(standard_1020)}
            node_scale, node_groups = [], []
            for s, lvl in enumerate(levels):
                for g in lvl:
                    node_scale.append(s)
                    node_groups.append(g)
            parents = [-1]
            for v in range(1, 142):
                s = node_scale[v]
                gset = set(node_groups[v])
                for p in range(142):
                    if node_scale[p] == s - 1 and gset.issubset(set(node_groups[p])):
                        parents.append(p)
                        break
            self._parents = parents
            self._t = 0
            self._bel = None
            self._g_mean = np.zeros((90, 3), dtype=np.float64)
            self._g_cov = np.tile(np.eye(3, dtype=np.float64), (90, 1, 1))
            contribs = np.stack([0.5 * (book + book @ kernels[s].T) for s in range(5)], axis=0)
            C_all = (
                contribs[0][:, None, None, None, None, :]
                + contribs[1][None, :, None, None, None, :]
                + contribs[2][None, None, :, None, None, :]
                + contribs[3][None, None, None, :, None, :]
                + contribs[4][None, None, None, None, :, :]
            ).reshape(3125, 6)
            self._C_all = C_all
            self._B_all = np.sqrt(C_all[:, 0::2] ** 2 + C_all[:, 1::2] ** 2)
            self._meta_done = True

    def forward(self, frame):
        import numpy as np
        self._init_meta(frame["book"], frame["kernels"])
        bank, aux, names = frame["bank"], frame["aux"], frame["names"]
        eeg, sigma, field = frame["eeg"], frame["sigma"], frame["field"]
        switch, global_p, zone_p, local_p = frame["switch"], frame["global_p"], frame["zone_p"], frame["local_p"]
        M = len(names)
        PARENTS = self._parents

        if self._t == 0:
            bel_pred = (
                switch[0, :][:, None, None, None, None]
                * global_p[0, :][None, :, None, None, None]
                * zone_p[0, :, 0, :][None, :, :, None, None]
                * zone_p[1, :, 0, :][None, :, None, :, None]
                * zone_p[2, :, 0, :][None, :, None, None, :]
            )
        else:
            b = np.tensordot(switch, self._bel, axes=([0], [0]))
            b = np.tensordot(b, global_p, axes=([1], [0]))
            b = np.transpose(b, (0, 4, 1, 2, 3))
            b = np.einsum("urabc,raq->urqbc", b, zone_p[0])
            b = np.einsum("urabc,rbq->uraqc", b, zone_p[1])
            b = np.einsum("urabc,rcq->urabq", b, zone_p[2])
            bel_pred = b

        pres_idx = np.array([self._name_to_idx[n] for n in names], dtype=np.int64)
        C_all = self._C_all
        aux_in = (aux @ bank.T) / 100.0
        L_pres = {}
        h_fix, s_fix = 0.06, 0.05

        if M > 0:
            X = np.vstack([bank, aux]).T
            P_weak = np.diag([1e-3] * 6 + [1.0] * 3)
            for i, c in enumerate(pres_idx):
                c = int(c)
                y = eeg[i]
                if self._t == 0:
                    gp_mu = np.zeros(3, dtype=np.float64)
                    gp_cov = np.eye(3, dtype=np.float64)
                else:
                    gp_mu = self._g_mean[c]
                    gp_cov = self._g_cov[c] + (s_fix ** 2) * np.eye(3)

                w = np.full(200, 1.0 / 2.25, dtype=np.float64)
                for _ in range(5):
                    sol = np.linalg.solve((X.T * w) @ X + P_weak, X.T @ (w * y))
                    res = y - X @ sol
                    abs_r = np.abs(res)
                    w = np.where(abs_r <= 4.5, 1.0 / 2.25, 4.5 / (2.25 * abs_r + 1e-9))

                H_bb = (bank * w) @ bank.T
                H_ba = (bank * w) @ aux.T
                H_aa = (aux * w) @ aux.T
                r_b = bank @ (w * y)
                r_a = aux @ (w * y)
                H_bb_reg = H_bb + 1e-6 * np.eye(6)
                I_oob = H_aa - H_ba.T @ np.linalg.solve(H_bb_reg, H_ba)
                I_oob = 0.5 * (I_oob + I_oob.T)
                h_oob = r_a - H_ba.T @ np.linalg.solve(H_bb_reg, r_b)

                if self._t > 0:
                    Lam0 = np.linalg.inv(gp_cov)
                    P0 = I_oob + Lam0
                    b0 = h_oob + Lam0 @ gp_mu
                    ll0 = (
                        np.log(1.0 - h_fix)
                        + 0.5 * np.linalg.slogdet(Lam0)[1]
                        - 0.5 * np.linalg.slogdet(P0)[1]
                        - 0.5 * float(gp_mu @ (Lam0 @ gp_mu))
                        + 0.5 * float(b0 @ np.linalg.solve(P0, b0))
                    )
                    P1 = I_oob + np.eye(3)
                    ll1 = (
                        np.log(h_fix)
                        - 0.5 * np.linalg.slogdet(P1)[1]
                        + 0.5 * float(h_oob @ np.linalg.solve(P1, h_oob))
                    )
                    if ll1 > ll0:
                        gp_mu = np.zeros(3, dtype=np.float64)
                        gp_cov = np.eye(3, dtype=np.float64)

                Lam_pr = np.linalg.inv(gp_cov)
                Lam_post = I_oob + Lam_pr
                g_hat = np.linalg.solve(Lam_post, h_oob + Lam_pr @ gp_mu)
                g_cov_post = np.linalg.inv(Lam_post)
                self._g_mean[c] = g_hat
                self._g_cov[c] = g_cov_post

                theta_hat = np.linalg.solve(H_bb_reg, r_b - H_ba @ g_hat)
                cov_eff = np.diag(sigma[i] ** 2) + np.linalg.inv(H_bb_reg) + aux_in.T @ g_cov_post @ aux_in
                Lam_c = np.linalg.inv(cov_eff)
                eta_c = Lam_c @ theta_hat

                LC = C_all @ Lam_c
                qb = -0.5 * np.sum(LC * C_all, axis=1) + C_all @ eta_c
                L_c = np.empty((3, 3125), dtype=np.float64)
                for u in range(3):
                    fu = field[u, i]
                    L_c[u] = qb - LC @ fu - 0.5 * float(fu @ (Lam_c @ fu)) + float(fu @ eta_c)
                L_pres[c] = L_c.reshape(3, 5, 5, 5, 5, 5)

        pres_set = set(pres_idx.tolist())
        if self._t > 0:
            for c in range(90):
                if c not in pres_set:
                    mu0 = self._g_mean[c]
                    cov0 = self._g_cov[c] + (s_fix ** 2) * np.eye(3)
                    mu_m = (1.0 - h_fix) * mu0
                    self._g_mean[c] = mu_m
                    self._g_cov[c] = (
                        (1.0 - h_fix) * (cov0 + np.outer(mu0 - mu_m, mu0 - mu_m))
                        + h_fix * (np.eye(3) + np.outer(mu_m, mu_m))
                    )

        log_lp = np.log(local_p)
        L_3 = [np.zeros((3, 5, 5, 5, 5), dtype=np.float64) for _ in range(36)]
        for c, L_c in sorted(L_pres.items()):
            v4 = 52 + c
            v3 = PARENTS[v4]
            tmp = L_c + log_lp[v4 - 4][None, None, None, None, :, :]
            mx = np.max(tmp, axis=-1)
            L_3[v3 - 16] += mx + np.log(np.sum(np.exp(tmp - mx[..., None]), axis=-1))

        L_2 = [np.zeros((3, 5, 5, 5), dtype=np.float64) for _ in range(12)]
        for idx3 in range(36):
            v3 = 16 + idx3
            v2 = PARENTS[v3]
            tmp = L_3[idx3] + log_lp[v3 - 4][None, None, None, :, :]
            mx = np.max(tmp, axis=-1)
            L_2[v2 - 4] += mx + np.log(np.sum(np.exp(tmp - mx[..., None]), axis=-1))

        L_zone = np.zeros((3, 3, 5, 5), dtype=np.float64)
        for idx2 in range(12):
            v2 = 4 + idx2
            k = PARENTS[v2] - 1
            tmp = L_2[idx2] + log_lp[v2 - 4][None, None, :, :]
            mx = np.max(tmp, axis=-1)
            L_zone[:, k] += mx + np.log(np.sum(np.exp(tmp - mx[..., None]), axis=-1))

        log_bel = (
            np.log(np.maximum(bel_pred, 1e-300))
            + L_zone[:, 0, :, :, None, None]
            + L_zone[:, 1, :, None, :, None]
            + L_zone[:, 2, :, None, None, :]
        )
        log_bel -= np.max(log_bel)
        bel = np.exp(log_bel)
        bel /= np.sum(bel)
        self._bel = bel

        P = np.zeros((142, 5), dtype=np.float64)
        A = np.zeros((90, 3), dtype=np.float64)
        P[0] = bel.sum(axis=(0, 2, 3, 4))
        post_urz = [bel.sum(axis=(3, 4)), bel.sum(axis=(2, 4)), bel.sum(axis=(2, 3))]
        for k in range(3):
            P[1 + k] = post_urz[k].sum(axis=(0, 1))

        post_2 = [None] * 12
        for idx2 in range(12):
            v2 = 4 + idx2
            k = PARENTS[v2] - 1
            tmp = L_2[idx2] + log_lp[v2 - 4][None, None, :, :]
            tmp -= np.max(tmp, axis=-1, keepdims=True)
            cond = np.exp(tmp)
            cond /= cond.sum(axis=-1, keepdims=True)
            p2 = post_urz[k][..., None] * cond
            post_2[idx2] = p2
            P[v2] = p2.sum(axis=(0, 1, 2))

        post_3 = [None] * 36
        for idx3 in range(36):
            v3 = 16 + idx3
            v2 = PARENTS[v3]
            tmp = L_3[idx3] + log_lp[v3 - 4][None, None, None, :, :]
            tmp -= np.max(tmp, axis=-1, keepdims=True)
            cond = np.exp(tmp)
            cond /= cond.sum(axis=-1, keepdims=True)
            p3 = post_2[v2 - 4][..., None] * cond
            post_3[idx3] = p3
            P[v3] = p3.sum(axis=(0, 1, 2, 3))

        B_all = self._B_all
        for c in range(90):
            v4 = 52 + c
            v3 = PARENTS[v4]
            p3 = post_3[v3 - 16]
            if c in L_pres:
                tmp = L_pres[c] + log_lp[v4 - 4][None, None, None, None, :, :]
                tmp -= np.max(tmp, axis=-1, keepdims=True)
                cond = np.exp(tmp)
                cond /= cond.sum(axis=-1, keepdims=True)
                joint = (p3[..., None] * cond).sum(axis=0)
            else:
                joint = p3.sum(axis=0)[..., None] * local_p[v4 - 4][None, None, None, :, :]
            P[v4] = joint.sum(axis=(0, 1, 2, 3))
            A[c] = joint.reshape(3125) @ B_all

        P = np.clip(P, 0.0, 1.0)
        P /= P.sum(axis=1, keepdims=True)
        A = np.clip(A, 0.0, 100.0)
        self._t += 1
        return P.copy(), A.copy()
'''

BLIND_REF_SOLVER = '''    def _init_meta(self, book, kernels):
        import numpy as np
        if not hasattr(self, "_meta_done"):
            levels = [ms_ch_dict[f"ch_lst_scale{i}"] for i in range(5)]
            self._name_to_idx = {n: i for i, n in enumerate(standard_1020)}
            node_scale, node_groups = [], []
            for s, lvl in enumerate(levels):
                for g in lvl:
                    node_scale.append(s)
                    node_groups.append(g)
            parents = [-1]
            for v in range(1, 142):
                s = node_scale[v]
                gset = set(node_groups[v])
                for p in range(142):
                    if node_scale[p] == s - 1 and gset.issubset(set(node_groups[p])):
                        parents.append(p)
                        break
            self._parents = parents
            self._t = 0
            self._bel = None
            self._g_mean = np.zeros((90, 3), dtype=np.float64)
            self._g_cov = np.tile(np.eye(3, dtype=np.float64), (90, 1, 1))
            self._h_est = 0.06
            self._s_est = 0.05
            self._p_est = 0.08
            self._imp_num = 1.6
            self._imp_den = 20.0
            self._reset_num = 0.6
            self._reset_den = 10.0
            self._drift_ss = (0.05 ** 2) * 30.0
            self._drift_dof = 30.0
            contribs = np.stack([0.5 * (book + book @ kernels[s].T) for s in range(5)], axis=0)
            C_all = (
                contribs[0][:, None, None, None, None, :]
                + contribs[1][None, :, None, None, None, :]
                + contribs[2][None, None, :, None, None, :]
                + contribs[3][None, None, None, :, None, :]
                + contribs[4][None, None, None, None, :, :]
            ).reshape(3125, 6)
            self._C_all = C_all
            self._B_all = np.sqrt(C_all[:, 0::2] ** 2 + C_all[:, 1::2] ** 2)
            self._meta_done = True

    def _irls_batch(self, Y, X, g_mu, g_cov_inv, p_imp):
        import numpy as np
        M = Y.shape[0]
        v0, v1 = 2.25, 9027.25
        log_c0 = np.log(1.0 - p_imp) - 0.5 * np.log(2.0 * np.pi * v0)
        log_c1 = np.log(p_imp) - 0.5 * np.log(2.0 * np.pi * v1)
        P_prior = np.zeros((M, 9, 9), dtype=np.float64)
        P_prior[:, :6, :6] = np.eye(6) / 100.0
        P_prior[:, 6:, 6:] = g_cov_inv
        h_prior = np.zeros((M, 9), dtype=np.float64)
        h_prior[:, 6:] = np.einsum("mij,mj->mi", g_cov_inv, g_mu)
        w = np.full((M, 200), 1.0 / v0, dtype=np.float64)
        for it in range(6):
            A = np.einsum("ni,mn,nj->mij", X, w, X) + P_prior
            b = np.einsum("ni,mn->mi", X, w * Y) + h_prior
            sol = np.linalg.solve(A, b[..., None])[..., 0]
            res = Y - sol @ X.T
            if it == 0:
                mad = 1.4826 * np.median(np.abs(res), axis=1, keepdims=True)
                scale2 = np.maximum(mad ** 2, v0)
                lp0 = log_c0 - 0.5 * (res ** 2) / scale2
                lp1 = log_c1 - 0.5 * (res ** 2) / v1
            else:
                lp0 = log_c0 - 0.5 * (res ** 2) / v0
                lp1 = log_c1 - 0.5 * (res ** 2) / v1
            r_prob = 1.0 / (1.0 + np.exp(np.clip(lp1 - lp0, -40.0, 40.0)))
            w = r_prob / v0 + (1.0 - r_prob) / v1
        return w, r_prob

    def _marginal_batch(self, Y, bank, aux, W, g_mu, g_cov_inv, logdet_lg, sigma):
        import numpy as np
        WY = W * Y
        r_yy = np.sum(Y * WY, axis=1)
        H_bb = np.einsum("in,mn,jn->mij", bank, W, bank)
        H_ba = np.einsum("in,mn,jn->mij", bank, W, aux)
        H_aa = np.einsum("in,mn,jn->mij", aux, W, aux)
        r_b = WY @ bank.T
        r_a = WY @ aux.T
        P_g = H_aa + g_cov_inv
        _, logdet_pg = np.linalg.slogdet(P_g)
        b_g = r_a + np.einsum("mij,mj->mi", g_cov_inv, g_mu)
        P_g_inv_HbaT = np.linalg.solve(P_g, np.swapaxes(H_ba, 1, 2))
        P_g_inv_bg = np.linalg.solve(P_g, b_g[..., None])[..., 0]
        Q = H_bb - np.einsum("mik,mkj->mij", H_ba, P_g_inv_HbaT)
        Q = 0.5 * (Q + np.swapaxes(Q, 1, 2))
        h = r_b - np.einsum("mik,mk->mi", H_ba, P_g_inv_bg)
        const_g = (
            -0.5 * r_yy + 0.5 * logdet_lg - 0.5 * logdet_pg
            - 0.5 * np.einsum("mi,mij,mj->m", g_mu, g_cov_inv, g_mu)
            + 0.5 * np.sum(b_g * P_g_inv_bg, axis=1)
        )
        s2 = sigma ** 2
        A_mat = np.eye(6)[None, :, :] + Q * s2[:, None, :]
        _, logdet_A = np.linalg.slogdet(A_mat)
        Lam_c = np.linalg.solve(A_mat, Q)
        Lam_c = 0.5 * (Lam_c + np.swapaxes(Lam_c, 1, 2))
        eta_c = np.linalg.solve(A_mat, h[..., None])[..., 0]
        const_e = -0.5 * logdet_A + 0.5 * np.sum(h * s2 * eta_c, axis=1)
        return Lam_c, eta_c, const_g + const_e, (H_bb, H_ba, H_aa, r_b, r_a)

    def _g_post(self, H_bb, H_ba, H_aa, r_b, r_a, g_mu, g_cov_inv, mu_hat, s2_eff):
        import numpy as np
        r_b_eff = r_b - H_bb @ mu_hat
        r_a_eff = r_a - H_ba.T @ mu_hat
        P_e = H_bb + np.diag(1.0 / np.maximum(s2_eff, 1e-6))
        Lam_g = H_aa - H_ba.T @ np.linalg.solve(P_e, H_ba) + g_cov_inv
        Lam_g = 0.5 * (Lam_g + Lam_g.T)
        rhs_g = r_a_eff - H_ba.T @ np.linalg.solve(P_e, r_b_eff) + g_cov_inv @ g_mu
        return Lam_g, np.linalg.solve(Lam_g, rhs_g)

    def forward(self, frame):
        import numpy as np
        self._init_meta(frame["book"], frame["kernels"])
        bank, aux, names = frame["bank"], frame["aux"], frame["names"]
        eeg, sigma, field = frame["eeg"], frame["sigma"], frame["field"]
        switch, global_p, zone_p, local_p = frame["switch"], frame["global_p"], frame["zone_p"], frame["local_p"]
        M = len(names)
        PARENTS = self._parents

        if self._t == 0:
            bel_pred = (
                switch[0, :][:, None, None, None, None]
                * global_p[0, :][None, :, None, None, None]
                * zone_p[0, :, 0, :][None, :, :, None, None]
                * zone_p[1, :, 0, :][None, :, None, :, None]
                * zone_p[2, :, 0, :][None, :, None, None, :]
            )
        else:
            b = np.tensordot(switch, self._bel, axes=([0], [0]))
            b = np.tensordot(b, global_p, axes=([1], [0]))
            b = np.transpose(b, (0, 4, 1, 2, 3))
            b = np.einsum("urabc,raq->urqbc", b, zone_p[0])
            b = np.einsum("urabc,rbq->uraqc", b, zone_p[1])
            b = np.einsum("urabc,rcq->urabq", b, zone_p[2])
            bel_pred = b

        h_est, s_est, p_est = self._h_est, self._s_est, self._p_est
        # Sort received channels into canonical order for exact row-order invariance!
        raw_idx = np.array([self._name_to_idx[n] for n in names], dtype=np.int64)
        order = np.argsort(raw_idx)
        pres_idx = raw_idx[order]
        eeg_s = eeg[order]
        sigma_s = sigma[order]
        field_s = field[:, order, :]
        pres_map = {int(c): i for i, c in enumerate(pres_idx)}
        C_all = self._C_all

        L_pres = {}
        if M > 0:
            X = np.vstack([bank, aux]).T
            if self._t == 0:
                g_mu0 = np.zeros((M, 3), dtype=np.float64)
                g_cov0_inv = np.tile(np.eye(3), (M, 1, 1))
                logdet0 = np.zeros(M, dtype=np.float64)
                w0, r0 = self._irls_batch(eeg_s, X, g_mu0, g_cov0_inv, p_est)
                Lam0, eta0, c0, st0 = self._marginal_batch(eeg_s, bank, aux, w0, g_mu0, g_cov0_inv, logdet0, sigma_s)
                imp_obs = 1.0 - r0.mean(axis=1)
                self._imp_num += float(np.sum(imp_obs))
                self._imp_den += float(M)
                self._p_est = float(np.clip(self._imp_num / self._imp_den, 0.04, 0.13))
                for i, c in enumerate(pres_idx):
                    LC = C_all @ Lam0[i]
                    qb = -0.5 * np.sum(LC * C_all, axis=1) + C_all @ eta0[i]
                    L_c = np.empty((3, 3125), dtype=np.float64)
                    for u in range(3):
                        fu = field_s[u, i]
                        L_c[u] = qb - LC @ fu - 0.5 * float(fu @ (Lam0[i] @ fu)) + float(fu @ eta0[i]) + c0[i]
                    L_pres[int(c)] = L_c.reshape(3, 5, 5, 5, 5, 5)
            else:
                g_mu0 = self._g_mean[pres_idx]
                g_cov0 = self._g_cov[pres_idx] + (s_est ** 2) * np.eye(3)[None, :, :]
                g_cov0_inv = np.linalg.inv(g_cov0)
                _, logdet0 = np.linalg.slogdet(g_cov0_inv)
                g_mu1 = np.zeros((M, 3), dtype=np.float64)
                g_cov1_inv = np.tile(np.eye(3), (M, 1, 1))
                logdet1 = np.zeros(M, dtype=np.float64)
                w0, r0 = self._irls_batch(eeg_s, X, g_mu0, g_cov0_inv, p_est)
                w1, r1 = self._irls_batch(eeg_s, X, g_mu1, g_cov1_inv, p_est)
                Lam0, eta0, c0, st0 = self._marginal_batch(eeg_s, bank, aux, w0, g_mu0, g_cov0_inv, logdet0, sigma_s)
                Lam1, eta1, c1, st1 = self._marginal_batch(eeg_s, bank, aux, w1, g_mu1, g_cov1_inv, logdet1, sigma_s)
                v0, v1 = 2.25, 9027.25
                rc0 = np.clip(r0, 1e-9, 1.0 - 1e-9)
                rc1 = np.clip(r1, 1e-9, 1.0 - 1e-9)
                adj0 = np.sum(rc0 * (np.log(1.0 - p_est) - 0.5 * np.log(v0)) + (1.0 - rc0) * (np.log(p_est) - 0.5 * np.log(v1))
                              - rc0 * np.log(rc0) - (1.0 - rc0) * np.log(1.0 - rc0), axis=1)
                adj1 = np.sum(rc1 * (np.log(1.0 - p_est) - 0.5 * np.log(v0)) + (1.0 - rc1) * (np.log(p_est) - 0.5 * np.log(v1))
                              - rc1 * np.log(rc1) - (1.0 - rc1) * np.log(1.0 - rc1), axis=1)
                c0 = c0 + adj0 + np.log(1.0 - h_est)
                c1 = c1 + adj1 + np.log(h_est)
                l0_cache, l1_cache = {}, {}
                for i, c in enumerate(pres_idx):
                    LC0 = C_all @ Lam0[i]
                    q0 = -0.5 * np.sum(LC0 * C_all, axis=1) + C_all @ eta0[i]
                    LC1 = C_all @ Lam1[i]
                    q1 = -0.5 * np.sum(LC1 * C_all, axis=1) + C_all @ eta1[i]
                    L_c = np.empty((3, 3125), dtype=np.float64)
                    l0_a = np.empty((3, 3125), dtype=np.float64)
                    l1_a = np.empty((3, 3125), dtype=np.float64)
                    for u in range(3):
                        fu = field_s[u, i]
                        l0 = q0 - LC0 @ fu - 0.5 * float(fu @ (Lam0[i] @ fu)) + float(fu @ eta0[i]) + c0[i]
                        l1 = q1 - LC1 @ fu - 0.5 * float(fu @ (Lam1[i] @ fu)) + float(fu @ eta1[i]) + c1[i]
                        l0_a[u] = l0
                        l1_a[u] = l1
                        mx = np.maximum(l0, l1)
                        L_c[u] = mx + np.log(np.exp(l0 - mx) + np.exp(l1 - mx))
                    L_pres[int(c)] = L_c.reshape(3, 5, 5, 5, 5, 5)
                    l0_cache[int(c)] = l0_a
                    l1_cache[int(c)] = l1_a

        log_lp = np.log(local_p)
        L_3 = [np.zeros((3, 5, 5, 5, 5), dtype=np.float64) for _ in range(36)]
        for c, L_c in L_pres.items():
            v4 = 52 + c
            v3 = PARENTS[v4]
            tmp = L_c + log_lp[v4 - 4][None, None, None, None, :, :]
            mx = np.max(tmp, axis=-1)
            L_3[v3 - 16] += mx + np.log(np.sum(np.exp(tmp - mx[..., None]), axis=-1))

        L_2 = [np.zeros((3, 5, 5, 5), dtype=np.float64) for _ in range(12)]
        for idx3 in range(36):
            v3 = 16 + idx3
            v2 = PARENTS[v3]
            tmp = L_3[idx3] + log_lp[v3 - 4][None, None, None, :, :]
            mx = np.max(tmp, axis=-1)
            L_2[v2 - 4] += mx + np.log(np.sum(np.exp(tmp - mx[..., None]), axis=-1))

        L_zone = np.zeros((3, 3, 5, 5), dtype=np.float64)
        for idx2 in range(12):
            v2 = 4 + idx2
            k = PARENTS[v2] - 1
            tmp = L_2[idx2] + log_lp[v2 - 4][None, None, :, :]
            mx = np.max(tmp, axis=-1)
            L_zone[:, k] += mx + np.log(np.sum(np.exp(tmp - mx[..., None]), axis=-1))

        log_bel = (
            np.log(np.maximum(bel_pred, 1e-300))
            + L_zone[:, 0, :, :, None, None]
            + L_zone[:, 1, :, None, :, None]
            + L_zone[:, 2, :, None, None, :]
        )
        log_bel -= np.max(log_bel)
        bel = np.exp(log_bel)
        bel /= np.sum(bel)
        self._bel = bel

        P = np.zeros((142, 5), dtype=np.float64)
        A = np.zeros((90, 3), dtype=np.float64)
        P[0] = bel.sum(axis=(0, 2, 3, 4))
        post_urz = [bel.sum(axis=(3, 4)), bel.sum(axis=(2, 4)), bel.sum(axis=(2, 3))]
        for k in range(3):
            P[1 + k] = post_urz[k].sum(axis=(0, 1))

        post_2 = [None] * 12
        for idx2 in range(12):
            v2 = 4 + idx2
            k = PARENTS[v2] - 1
            tmp = L_2[idx2] + log_lp[v2 - 4][None, None, :, :]
            tmp -= np.max(tmp, axis=-1, keepdims=True)
            cond = np.exp(tmp)
            cond /= cond.sum(axis=-1, keepdims=True)
            p2 = post_urz[k][..., None] * cond
            post_2[idx2] = p2
            P[v2] = p2.sum(axis=(0, 1, 2))

        post_3 = [None] * 36
        for idx3 in range(36):
            v3 = 16 + idx3
            v2 = PARENTS[v3]
            tmp = L_3[idx3] + log_lp[v3 - 4][None, None, None, :, :]
            tmp -= np.max(tmp, axis=-1, keepdims=True)
            cond = np.exp(tmp)
            cond /= cond.sum(axis=-1, keepdims=True)
            p3 = post_2[v2 - 4][..., None] * cond
            post_3[idx3] = p3
            P[v3] = p3.sum(axis=(0, 1, 2, 3))

        B_all = self._B_all
        imp_list = []
        for c in range(90):
            v4 = 52 + c
            v3 = PARENTS[v4]
            p3 = post_3[v3 - 16]
            if c in L_pres:
                tmp = L_pres[c] + log_lp[v4 - 4][None, None, None, None, :, :]
                tmp -= np.max(tmp, axis=-1, keepdims=True)
                cond = np.exp(tmp)
                cond /= cond.sum(axis=-1, keepdims=True)
                p4_u = p3[..., None] * cond
                joint = p4_u.sum(axis=0)
                jflat = joint.reshape(3125)
                P[v4] = joint.sum(axis=(0, 1, 2, 3))
                A[c] = jflat @ B_all

                i = pres_map[c]
                p_u = p4_u.sum(axis=(1, 2, 3, 4, 5))
                C_hat = jflat @ C_all
                mu_hat = C_hat + p_u @ field_s[:, i, :]
                s2_eff = sigma_s[i] ** 2 + np.maximum(jflat @ (C_all ** 2) - C_hat ** 2, 0.0)
                if self._t == 0:
                    Lam_g, mu_g = self._g_post(st0[0][i], st0[1][i], st0[2][i], st0[3][i], st0[4][i],
                                               np.zeros(3), np.eye(3), mu_hat, s2_eff)
                    self._g_mean[c] = mu_g
                    self._g_cov[c] = np.linalg.inv(Lam_g)
                else:
                    p4_flat = p4_u.reshape(3, 3125)
                    r_mat = 1.0 / (1.0 + np.exp(-np.clip(l1_cache[c] - l0_cache[c], -40.0, 40.0)))
                    p_rst = float(np.sum(p4_flat * r_mat))
                    Lam0_g, mu0_g = self._g_post(st0[0][i], st0[1][i], st0[2][i], st0[3][i], st0[4][i],
                                                 g_mu0[i], g_cov0_inv[i], mu_hat, s2_eff)
                    cov0_g = np.linalg.inv(Lam0_g)
                    Lam1_g, mu1_g = self._g_post(st1[0][i], st1[1][i], st1[2][i], st1[3][i], st1[4][i],
                                                 np.zeros(3), np.eye(3), mu_hat, s2_eff)
                    cov1_g = np.linalg.inv(Lam1_g)
                    mu_m = (1.0 - p_rst) * mu0_g + p_rst * mu1_g
                    d0, d1 = mu0_g - mu_m, mu1_g - mu_m
                    self._g_mean[c] = mu_m
                    self._g_cov[c] = (1.0 - p_rst) * (cov0_g + np.outer(d0, d0)) + p_rst * (cov1_g + np.outer(d1, d1))
                    self._reset_num += p_rst
                    self._reset_den += 1.0
                    imp_list.append((1.0 - p_rst) * (1.0 - r0[i].mean()) + p_rst * (1.0 - r1[i].mean()))
                    if p_rst < 0.3:
                        dg = mu0_g - g_mu0[i]
                        self._drift_ss += (1.0 - p_rst) * float(np.dot(dg, dg))
                        self._drift_dof += (1.0 - p_rst) * 3.0
            else:
                joint = p3.sum(axis=0)[..., None] * local_p[v4 - 4][None, None, None, :, :]
                P[v4] = joint.sum(axis=(0, 1, 2, 3))
                A[c] = joint.reshape(3125) @ B_all
                if self._t > 0:
                    mu0 = self._g_mean[c]
                    cov0 = self._g_cov[c] + (s_est ** 2) * np.eye(3)
                    mu_m = (1.0 - h_est) * mu0
                    self._g_mean[c] = mu_m
                    self._g_cov[c] = (
                        (1.0 - h_est) * (cov0 + np.outer(mu0 - mu_m, mu0 - mu_m))
                        + h_est * (np.eye(3) + np.outer(mu_m, mu_m))
                    )

        if imp_list:
            self._imp_num += float(np.sum(imp_list))
            self._imp_den += float(len(imp_list))
            self._p_est = float(np.clip(self._imp_num / self._imp_den, 0.04, 0.13))
        if self._t > 0 and self._reset_den > 10.0:
            self._h_est = float(np.clip(self._reset_num / self._reset_den, 0.02, 0.12))
            self._s_est = float(np.clip(np.sqrt(self._drift_ss / max(self._drift_dof, 1.0)), 0.03, 0.07))

        P = np.clip(P, 0.0, 1.0)
        P /= P.sum(axis=1, keepdims=True)
        A = np.clip(A, 0.0, 100.0)
        self._t += 1
        return P.copy(), A.copy()
'''


def run_control(name, quant_bytes):
    os.makedirs(OUT_DIR, exist_ok=True)
    log_dir = os.path.join(OUT_DIR, name)
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    os.makedirs(log_dir, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"ctrl_{name}_") as td:
        ws = os.path.join(td, "workspace")
        shutil.copytree(ENV_DIR, ws)
        if quant_bytes is not None:
            with open(os.path.join(ws, "model", "norm_ms_quantizer.py"), "wb") as f:
                f.write(quant_bytes)

        t0 = time.time()
        cmd = [
            "docker", "run", "--rm",
            "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{ws}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{log_dir}:/logs/verifier",
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        elapsed = time.time() - t0

    reward = open(os.path.join(log_dir, "reward.txt")).read().strip()
    results = json.load(open(os.path.join(log_dir, "results.json")))
    print(f"[{name}] rc={proc.returncode} reward={reward} pass={results['counts']['pass']}/{results['counts']['total']} elapsed={elapsed:.1f}s")
    if proc.stdout.strip():
        print("  stdout:", proc.stdout.strip())
    if proc.stderr.strip():
        print("  stderr:", proc.stderr.strip()[:300])
    failed_cases = [f"{c['family']}:{c['name']}({c['detail'][:60]})" for c in results["cases"] if not c["passed"]]
    print(f"  failed ({len(failed_cases)}): {failed_cases[:8]}")
    return {"name": name, "reward": float(reward), "elapsed": round(elapsed, 2), "counts": results["counts"], "families": results["families"]}


def main():
    r0_path = os.path.join(AUTH_DIR, "a-controls", "r0_winner", "norm_ms_quantizer.py")
    r0_bytes = open(r0_path, "rb").read()

    controls = [
        ("ctrl1_nop", None),
        ("ctrl2_standalone_bypass", CTRL2_BYPASS.encode("utf-8")),
        ("ctrl3_decoupled_naive", PREFIX_BYTES + CTRL3_DECOUPLED_NAIVE.encode("utf-8")),
        ("ctrl4_strong_competent_baseline", PREFIX_BYTES + CTRL4_STRONG.encode("utf-8")),
        ("ctrl5_r0_winner_archived", r0_bytes),
        ("ref_blind_bayes", PREFIX_BYTES + BLIND_REF_SOLVER.encode("utf-8")),
    ]

    summary = []
    for name, qbytes in controls:
        summary.append(run_control(name, qbytes))

    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== SUMMARY ===")
    for s in summary:
        print(f"  {s['name']:34s} reward={s['reward']:.1f}  pass={s['counts']['pass']}/{s['counts']['total']}  elapsed={s['elapsed']:.1f}s")


if __name__ == "__main__":
    main()

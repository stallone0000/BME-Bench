"""Run Round-2 independent wrong controls against frozen /tests/test.sh."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r2_blind_ref import BLIND_REF_R2_TAIL

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-221-neurips-thd-bar-topology-hierarchi"
AUTH_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-221-neurips-thd-bar-topology-hierarchi"
TESTS_DIR = os.path.join(TASK_DIR, "tests")
ENV_MODEL_DIR = os.path.join(TASK_DIR, "environment", "model")
OUT_DIR = os.path.join(AUTH_DIR, "b-controls", "r2_results")
IMAGE = "bmebench-b-bme-221-neurips-thd-bar-topology-hierarchi:verify"

PREFIX_BYTES = open(os.path.join(ENV_MODEL_DIR, "norm_ms_quantizer.py"), "rb").read()[:4768]

BYPASS_TAIL = """    def forward(self, frame):
        import numpy as np
        gp = frame["global_p"]
        zp = frame["zone_p"]
        lp = frame["local_p"]
        if not hasattr(self, "_t"):
            self._t = 0
            self._p_r = np.zeros(5, dtype=np.float64); self._p_r[0] = 1.0
            self._p_z = np.zeros((3, 5), dtype=np.float64); self._p_z[:, 0] = 1.0
            ch_to_idx = {c: i for i, c in enumerate(standard_1020)}
            self._anc = np.zeros((90, 5), dtype=np.int64)
            self._parent = [-1] * 142
            idx = 0
            scales = []
            chs_list = []
            for s, lvl in enumerate(self.levels):
                for g in lvl:
                    cs = [ch_to_idx[c] for c in g]
                    scales.append(s); chs_list.append(cs)
                    for c in cs: self._anc[c, s] = idx
                    idx += 1
            for n in range(1, 142):
                self._parent[n] = int(self._anc[chs_list[n][0], scales[n] - 1])
        pr = gp[0].copy() if self._t == 0 else self._p_r @ gp
        pz = np.empty((3, 5), dtype=np.float64)
        for z in range(3):
            if self._t == 0:
                pz[z] = pr @ zp[z, :, 0, :]
            else:
                pz[z] = np.einsum("r,p,rpc->c", pr, self._p_z[z], zp[z])
        self._p_r = pr / pr.sum()
        self._p_z = pz / pz.sum(axis=1, keepdims=True)
        self._t += 1
        P = np.zeros((142, 5), dtype=np.float64)
        P[0] = self._p_r
        P[1:4] = self._p_z
        for n in range(4, 142):
            P[n] = P[self._parent[n]] @ lp[n - 4]
        P = np.maximum(P, 0.0); P /= P.sum(axis=1, keepdims=True)
        D = self.decode(P[None], frame["book"], frame["kernels"])[0]
        A = np.stack([np.hypot(D[:, 0], D[:, 1]), np.hypot(D[:, 2], D[:, 3]), np.hypot(D[:, 4], D[:, 5])], axis=-1)
        return np.ascontiguousarray(P, dtype=np.float64), np.ascontiguousarray(np.clip(A, 0.0, 100.0), dtype=np.float64)
"""

DECOUPLED_STATIC_TAIL = """    def forward(self, frame):
        import numpy as np
        # Decoupled static baseline: naive L2 bank projection, ignores impulses, ignores aux g, ignores (b,a) lanes, ignores temporal state
        aux = frame["aux"]; names = frame["names"]; eeg = frame["eeg"]; bank = frame["bank"]
        sigma = frame["sigma"]; field = frame["field"]; book = frame["book"]; kernels = frame["kernels"]
        gp = frame["global_p"]; zp = frame["zone_p"]; lp = frame["local_p"]
        if not hasattr(self, "_anc"):
            ch_to_idx = {c: i for i, c in enumerate(standard_1020)}
            self._ch_to_idx = ch_to_idx
            self._anc = np.zeros((90, 5), dtype=np.int64)
            self._parent = [-1] * 142
            idx = 0; scales = []; chs_list = []
            for s, lvl in enumerate(self.levels):
                for g in lvl:
                    cs = [ch_to_idx[c] for c in g]
                    scales.append(s); chs_list.append(cs)
                    for c in cs: self._anc[c, s] = idx
                    idx += 1
            for n in range(1, 142):
                self._parent[n] = int(self._anc[chs_list[n][0], scales[n] - 1])
        v = np.stack([0.5 * (book + book @ kernels[s].T) for s in range(5)], axis=0)
        P = np.zeros((142, 5), dtype=np.float64)
        P[0] = gp[0]
        for z in range(3):
            P[1 + z] = P[0] @ zp[z, :, 0, :]
        for n in range(4, 142):
            P[n] = P[self._parent[n]] @ lp[n - 4]
        if len(names) > 0:
            # Naive L2 projection onto bank (no impulse rejection, no aux, no lanes)
            y_c = (eeg @ bank.T) * 0.01
            f_mean = field.mean(axis=0)
            y_adj = y_c - f_mean
            # Independent leaf update using prior mean for scales 0..3
            C_coarse = np.zeros((90, 6), dtype=np.float64)
            for s in range(4):
                C_coarse += P[self._anc[:, s]] @ v[s]
            for r_i, nm in enumerate(names):
                ci = self._ch_to_idx[nm]
                diff = y_adj[r_i][None, :] - C_coarse[ci][None, :] - v[4]  # (5, 6)
                inv_v = 1.0 / np.maximum(sigma[r_i] ** 2, 0.09)
                ll = -0.5 * np.sum((diff ** 2) * inv_v[None, :], axis=1) + np.log(np.maximum(P[52 + ci], 1e-12))
                ll -= np.max(ll)
                q = np.exp(ll); q /= q.sum()
                P[52 + ci] = q
        P = np.maximum(P, 0.0); P /= P.sum(axis=1, keepdims=True)
        D = self.decode(P[None], book, kernels)[0]
        A = np.stack([np.hypot(D[:, 0], D[:, 1]), np.hypot(D[:, 2], D[:, 3]), np.hypot(D[:, 4], D[:, 5])], axis=-1)
        return np.ascontiguousarray(P, dtype=np.float64), np.ascontiguousarray(np.clip(A, 0.0, 100.0), dtype=np.float64)
"""

STRONG_COMPETENT_TAIL = """    def forward(self, frame):
        import math
        import numpy as np
        # Strong competent classical/myopic baseline:
        # - Robust 2-Gaussian mixture EM impulse rejection on [bank; aux_out]
        # - Anchor-first exact 142-node tree BP + temporal HMM on (r, z, u)
        # - Per-channel Kalman gain tracking (NO reset mixture, NO disturbance interval!)
        # - Independent per-channel (b, a) search (NO cross-channel lane pairing!)
        # - Naive decoded amplitude ||D||_2 (NO exact path-expectation A!)
        if not hasattr(self, "_init_done"):
            self._init_done = True
            self._t = 0
            self._ch_to_idx = {c: i for i, c in enumerate(standard_1020)}
            self._anc = np.zeros((90, 5), dtype=np.int64)
            self._parent = [-1] * 142
            self._node_chs = []
            idx = 0; scales = []
            for s, lvl in enumerate(self.levels):
                for g in lvl:
                    cs = [self._ch_to_idx[c] for c in g]
                    scales.append(s); self._node_chs.append(cs)
                    for c in cs: self._anc[c, s] = idx
                    idx += 1
            for n in range(1, 142):
                self._parent[n] = int(self._anc[self._node_chs[n][0], scales[n] - 1])
            self._is_lane = np.array([(i % 3) != 0 for i in range(90)], dtype=bool)
            self._p_rz = None
            self._p_u = None
            self._g_mu = np.zeros((90, 3), dtype=np.float64)
            self._g_cov = np.broadcast_to(np.eye(3), (90, 3, 3)).copy()
            self._ba_prev = np.full(90, -1, dtype=np.int64)
            self._b_vals = np.array([-3, -2, -1, 0, 1, 2, 3], dtype=np.int64)
            self._a_vals = np.array([0.78, 1.0, 1.28], dtype=np.float64)

        def lse(a, axis=-1):
            m = np.max(a, axis=axis, keepdims=True)
            return np.squeeze(m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)), axis=axis)

        aux = frame["aux"]; names = frame["names"]; eeg = frame["eeg"]; bank = frame["bank"]
        sigma = frame["sigma"]; field = frame["field"]; switch = frame["switch"]
        book = frame["book"]; kernels = frame["kernels"]
        gp = frame["global_p"]; zp = frame["zone_p"]; lp = frame["local_p"]

        v = np.stack([0.5 * (book + book @ kernels[s].T) for s in range(5)], axis=0)
        C_flat = (
            v[0][:, None, None, None, None, :]
            + v[1][None, :, None, None, None, :]
            + v[2][None, None, :, None, None, :]
            + v[3][None, None, None, :, None, :]
            + v[4][None, None, None, None, :, :]
        ).reshape(3125, 6)
        C_outer = (C_flat[:, :, None] * C_flat[:, None, :]).reshape(3125, 36)

        if self._t == 0:
            p_rz_prior = (
                gp[0][:, None, None, None]
                * zp[0, :, 0, :][:, :, None, None]
                * zp[1, :, 0, :][:, None, :, None]
                * zp[2, :, 0, :][:, None, None, :]
            )
            p_u_prior = switch[0].copy()
        else:
            m0 = np.einsum("abcd,ae->ebcd", self._p_rz, gp)
            m1 = np.einsum("ebcd,ebf->efcd", m0, zp[0])
            m2 = np.einsum("efcd,ecg->efgd", m1, zp[1])
            p_rz_prior = np.einsum("efgd,edh->efgh", m2, zp[2])
            p_u_prior = self._p_u @ switch
        p_rz_prior = np.maximum(p_rz_prior, 1e-300); p_rz_prior /= p_rz_prior.sum()
        p_u_prior = np.maximum(p_u_prior, 1e-300); p_u_prior /= p_u_prior.sum()

        g_pred_mu = self._g_mu.copy() if self._t >= 1 else np.zeros((90, 3))
        g_pred_cov = (self._g_cov + (0.05 ** 2) * np.eye(3)[None]) if self._t >= 1 else np.broadcast_to(np.eye(3), (90, 3, 3)).copy()

        M = len(names)
        recv_map = {self._ch_to_idx[nm]: i for i, nm in enumerate(names)}
        if M == 0:
            self._p_rz = p_rz_prior; self._p_u = p_u_prior
            self._g_mu = g_pred_mu; self._g_cov = g_pred_cov
            self._t += 1
            P = np.zeros((142, 5), dtype=np.float64)
            P[0] = p_rz_prior.sum((1, 2, 3)); P[1] = p_rz_prior.sum((0, 2, 3))
            P[2] = p_rz_prior.sum((0, 1, 3)); P[3] = p_rz_prior.sum((0, 1, 2))
            for n in range(4, 142): P[n] = P[self._parent[n]] @ lp[n - 4]
            P = np.maximum(P, 0.0); P /= P.sum(axis=1, keepdims=True)
            D = self.decode(P[None], book, kernels)[0]
            A = np.stack([np.hypot(D[:, 0], D[:, 1]), np.hypot(D[:, 2], D[:, 3]), np.hypot(D[:, 4], D[:, 5])], axis=-1)
            return np.ascontiguousarray(P, dtype=np.float64), np.ascontiguousarray(np.clip(A, 0.0, 100.0), dtype=np.float64)

        # Robust 9D stats helper
        U_b = bank * 0.1
        aux_in = (aux @ bank.T) * 0.01
        aux_out = aux - aux_in @ bank
        _, s_s, vt_s = np.linalg.svd(aux_out, full_matrices=False)
        keep = s_s > 1e-6
        B = np.vstack([U_b, vt_s[keep]]) if np.any(keep) else U_b
        D_dim = B.shape[0]
        BB = (B[:, None, :] * B[None, :, :]).reshape(D_dim * D_dim, 200)
        eyeD = 1e-8 * np.eye(D_dim)[None]
        X9 = np.vstack([bank, aux])
        XX9 = (X9[:, None, :] * X9[None, :, :]).reshape(81, 200)

        def rob_stats(Y_b):
            K = Y_b.shape[0]
            th = Y_b @ B.T
            for _ in range(3):
                r = Y_b - th @ B
                sc = np.maximum(np.median(np.abs(r), axis=1, keepdims=True) * 1.4826, 2.0)
                w = 1.0 / (1.0 + (r / (2.5 * sc)) ** 2)
                G = (w @ BB.T).reshape(K, D_dim, D_dim) + eyeD
                th = np.linalg.solve(G, ((w * Y_b) @ B.T)[:, :, None])[:, :, 0]
            v0, v1 = 2.25, 2.25 + 95.0 ** 2
            lc0 = -0.5 * math.log(2.0 * math.pi * v0) + math.log(0.92)
            lc1 = -0.5 * math.log(2.0 * math.pi * v1) + math.log(0.08)
            for _ in range(2):
                r = Y_b - th @ B; r2 = r * r
                l0 = lc0 - 0.5 * r2 / v0; l1 = lc1 - 0.5 * r2 / v1
                mx = np.maximum(l0, l1); e0 = np.exp(l0 - mx); e1 = np.exp(l1 - mx)
                q0 = e0 / (e0 + e1)
                tau = q0 / v0 + (1.0 - q0) / v1
                G = (tau @ BB.T).reshape(K, D_dim, D_dim) + eyeD
                th = np.linalg.solve(G, ((tau * Y_b) @ B.T)[:, :, None])[:, :, 0]
            r = Y_b - th @ B; r2 = r * r
            l0 = lc0 - 0.5 * r2 / v0; l1 = lc1 - 0.5 * r2 / v1
            mx = np.maximum(l0, l1); e0 = np.exp(l0 - mx); e1 = np.exp(l1 - mx)
            q0 = e0 / (e0 + e1); tau = q0 / v0 + (1.0 - q0) / v1
            llb = np.sum(mx + np.log(e0 + e1), axis=1)
            yf = th @ B
            J9 = (tau @ XX9.T).reshape(K, 9, 9)
            h9 = (tau * yf) @ X9.T
            yfq = np.sum(tau * (yf ** 2), axis=1)
            return J9, h9, yfq, llb

        def marg_ge(J9, h9, yfq, llb, a_arr, sig_arr, gmu, gcov):
            K = J9.shape[0]
            a2 = (a_arr * a_arr)[:, None, None]
            Jcc = a2 * J9[:, :6, :6]; Jcg = a2 * J9[:, :6, 6:]; Jgg = a2 * J9[:, 6:, 6:]
            hc = a_arr[:, None] * h9[:, :6]; hg = a_arr[:, None] * h9[:, 6:]
            S_e = np.zeros((K, 6, 6)); idx6 = np.arange(6); S_e[:, idx6, idx6] = sig_arr ** 2
            eye3 = np.eye(3)[None]; eye6 = np.eye(6)[None]
            P0_reg = gcov + 1e-8 * eye3
            P0_inv = np.linalg.inv(P0_reg)
            Jg_post = P0_inv + Jgg
            _, ld_P0 = np.linalg.slogdet(P0_reg); _, ld_Jg = np.linalg.slogdet(Jg_post + 1e-8 * eye3)
            P0m = np.matmul(P0_inv, gmu[:, :, None])[:, :, 0]
            rhs_g = hg + P0m
            Jgc = np.swapaxes(Jcg, 1, 2)
            Jg_inv_Jgc = np.linalg.solve(Jg_post + 1e-8 * eye3, Jgc)
            Jg_inv_rhs = np.linalg.solve(Jg_post + 1e-8 * eye3, rhs_g[:, :, None])[:, :, 0]
            Jc_eff = 0.5 * (Jcc - np.matmul(Jcg, Jg_inv_Jgc) + np.swapaxes(Jcc - np.matmul(Jcg, Jg_inv_Jgc), 1, 2)) + 1e-8 * eye6
            hc_eff = hc - np.matmul(Jcg, Jg_inv_rhs[:, :, None])[:, :, 0]
            quad_g = -0.5 * yfq - 0.5 * np.sum(gmu * P0m, axis=1) + 0.5 * np.sum(rhs_g * Jg_inv_rhs, axis=1)
            const_g = llb + quad_g - 0.5 * (ld_P0 + ld_Jg)
            Jc_inv = np.linalg.inv(Jc_eff)
            mu_obs = np.matmul(Jc_inv, hc_eff[:, :, None])[:, :, 0]
            Cov_obs = 0.5 * (Jc_inv + S_e + np.swapaxes(Jc_inv + S_e, 1, 2))
            Prec_obs = np.linalg.inv(Cov_obs)
            _, ld_Jc = np.linalg.slogdet(Jc_eff); _, ld_Cov = np.linalg.slogdet(Cov_obs)
            const_c = const_g + 0.5 * np.sum(hc_eff * mu_obs, axis=1) - 0.5 * ld_Jc - 0.5 * ld_Cov
            # Exact Schur g update
            Se_inv = np.zeros((K, 6, 6)); Se_inv[:, idx6, idx6] = 1.0 / (sig_arr ** 2)
            Mc = Jcc + Se_inv
            Mc_inv_Jcg = np.linalg.solve(Mc, Jcg)
            Jg_eff = 0.5 * (Jg_post - np.matmul(Jgc, Mc_inv_Jcg) + np.swapaxes(Jg_post - np.matmul(Jgc, Mc_inv_Jcg), 1, 2)) + 1e-8 * eye3
            gc_ex = np.linalg.inv(Jg_eff)
            Mc_inv_hc = np.linalg.solve(Mc, hc[:, :, None])[:, :, 0]
            rhs_gb = rhs_g - np.matmul(Jgc, Mc_inv_hc[:, :, None])[:, :, 0]
            G_cf = np.swapaxes(Mc_inv_Jcg, 1, 2) * (1.0 / (sig_arr ** 2))[:, None, :]
            return const_c, mu_obs, Prec_obs, gc_ex, G_cf, rhs_gb

        def tree_bp(leaf_ll_u):
            log_lp = np.log(np.maximum(lp, 1e-300))
            log_pr = np.log(np.maximum(p_rz_prior, 1e-300))
            lp_s4 = log_lp[48:138]
            p_rz_u = np.empty((3, 5, 5, 5, 5)); path_u = np.empty((3, 90, 3125)); logZ = np.empty(3)
            for u_i in range(3):
                ll5 = leaf_ll_u[u_i].reshape(90, 5, 5, 5, 5, 5)
                lj = ll5 + lp_s4[:, None, None, None, :, :]
                m4 = lse(lj, axis=-1)
                a3 = np.zeros((36, 5, 5, 5, 5))
                for ci in range(90): a3[int(self._anc[ci, 3]) - 16] += m4[ci]
                j3 = a3 + log_lp[12:48, None, None, :, :]
                m3 = lse(j3, axis=-1)
                a2 = np.zeros((12, 5, 5, 5))
                for o3 in range(36): a2[self._parent[16 + o3] - 4] += m3[o3]
                j2 = a2 + log_lp[0:12, None, :, :]
                m2 = lse(j2, axis=-1)
                zl = np.zeros((3, 5, 5))
                for o2 in range(12): zl[self._parent[4 + o2] - 1] += m2[o2]
                ljrz = log_pr + zl[0][:, :, None, None] + zl[1][:, None, :, None] + zl[2][:, None, None, :]
                lz = float(lse(ljrz.reshape(-1)))
                logZ[u_i] = math.log(max(p_u_prior[u_i], 1e-300)) + lz
                prz = np.exp(ljrz - lz); p_rz_u[u_i] = prz
                pk = [prz.sum((2, 3)), prz.sum((1, 3)), prz.sum((1, 2))]
                ps2 = np.exp(j2 - m2[:, :, :, None]); ps3 = np.exp(j3 - m3[:, :, :, :, None]); ps4 = np.exp(lj - m4[:, :, :, :, :, None])
                for ci in range(90):
                    zi = int(self._anc[ci, 1]) - 1; o2 = int(self._anc[ci, 2]) - 4; o3 = int(self._anc[ci, 3]) - 16
                    path_u[u_i, ci] = (pk[zi][:, :, None, None, None] * ps2[o2][:, :, :, None, None] * ps3[o3][:, :, :, :, None] * ps4[ci]).reshape(3125)
            return p_rz_u, path_u, logZ

        # 1) Anchor-first inference
        anchor_chs = sorted([c for c in recv_map if not self._is_lane[c]])
        lane_chs = sorted([c for c in recv_map if self._is_lane[c]])
        leaf_ll_u = np.zeros((3, 90, 3125), dtype=np.float64)
        anc_pack = None
        if anchor_chs:
            ar = [recv_map[c] for c in anchor_chs]
            J9a, h9a, yfqa, llba = rob_stats(eeg[ar])
            anc_pack = marg_ge(J9a, h9a, yfqa, llba, np.ones(len(anchor_chs)), sigma[ar], g_pred_mu[anchor_chs], g_pred_cov[anchor_chs])
            cc, muo, Po = anc_pack[0], anc_pack[1], anc_pack[2]
            Ka = len(anchor_chs)
            f_k = np.swapaxes(field[:, ar, :], 0, 1)
            qC = Po.reshape(Ka, 36) @ C_outer.T
            du = muo[:, None, :] - f_k
            Pd = np.matmul(du, Po)
            qd = np.sum(Pd * du, axis=2)
            cr = (Pd.reshape(Ka * 3, 6) @ C_flat.T).reshape(Ka, 3, 3125)
            lla = cc[:, None, None] - 0.5 * (qC[:, None, :] - 2.0 * cr + qd[:, :, None])
            for idx_k, ci in enumerate(anchor_chs):
                leaf_ll_u[:, ci, :] = lla[idx_k]

        p_rz_u0, path_u0, logZ0 = tree_bp(leaf_ll_u)
        p_u0 = np.exp(logZ0 - lse(logZ0))
        # Expected C per channel from anchor-informed tree posterior
        path0 = np.tensordot(p_u0, path_u0, axes=([0], [0]))  # (90, 3125)
        E_C0 = path0 @ C_flat  # (90, 6)

        # 2) Independent per-channel (b, a) MAP selection using E_C0 + E[field] (NO lane pairing!)
        chosen_ba = {}
        lane_pack_chosen = {}
        if lane_chs:
            nl = len(lane_chs)
            lr = [recv_map[c] for c in lane_chs]
            Yl = np.empty((nl * 7, 200), dtype=np.float64)
            for ic, ri in enumerate(lr):
                for ib, bv in enumerate(self._b_vals):
                    Yl[ic * 7 + ib] = np.roll(eeg[ri], -int(bv)) if bv != 0 else eeg[ri]
            J9l, h9l, yfql, llbl = rob_stats(Yl)
            J9_21 = np.repeat(J9l, 3, axis=0); h9_21 = np.repeat(h9l, 3, axis=0)
            yfq_21 = np.repeat(yfql, 3, axis=0); llb_21 = np.repeat(llbl, 3, axis=0)
            a_21 = np.tile(self._a_vals, nl * 7)
            sig_21 = np.repeat(sigma[lr], 21, axis=0)
            gmu_21 = np.repeat(g_pred_mu[lane_chs], 21, axis=0)
            gcov_21 = np.repeat(g_pred_cov[lane_chs], 21, axis=0)
            lpack = marg_ge(J9_21, h9_21, yfq_21, llb_21, a_21, sig_21, gmu_21, gcov_21)
            cc_l, muo_l, Po_l = lpack[0], lpack[1], lpack[2]

            Cov_l = np.linalg.inv(Po_l)  # (nl*21, 6, 6)
            S_tot_all = Cov_l + 25.0 * np.eye(6)[None]
            _, ld1_all = np.linalg.slogdet(Cov_l)
            _, ld2_all = np.linalg.slogdet(S_tot_all)
            f_exp_all = np.tensordot(p_u0, field[:, lr, :], axes=([0], [0]))  # (nl, 6)
            target_all = E_C0[lane_chs] + f_exp_all  # (nl, 6)
            d_all = np.repeat(target_all, 21, axis=0) - muo_l  # (nl*21, 6)
            sol_all = np.linalg.solve(S_tot_all, d_all[:, :, None])[:, :, 0]
            scores_all = (cc_l + 0.5 * (ld1_all - ld2_all) - 0.5 * np.sum(d_all * sol_all, axis=1)).reshape(nl, 21)

            best_indices = []
            for ic, ci in enumerate(lane_chs):
                base = ic * 21
                scores = scores_all[ic].copy()
                if self._t >= 1 and self._ba_prev[ci] >= 0:
                    scores[self._ba_prev[ci]] += math.log(0.75 / (0.25 / 21.0))
                ba_best = int(np.argmax(scores))
                chosen_ba[ci] = ba_best
                self._ba_prev[ci] = ba_best
                best_indices.append(base + ba_best)
                lane_pack_chosen[ci] = base + ba_best

            bi = np.array(best_indices, dtype=np.int64)
            cc_b = cc_l[bi]; muo_b = muo_l[bi]; Po_b = Po_l[bi]
            f_kl = np.swapaxes(field[:, lr, :], 0, 1)
            qC = Po_b.reshape(nl, 36) @ C_outer.T
            du = muo_b[:, None, :] - f_kl
            Pd = np.matmul(du, Po_b)
            qd = np.sum(Pd * du, axis=2)
            cr = (Pd.reshape(nl * 3, 6) @ C_flat.T).reshape(nl, 3, 3125)
            lll = cc_b[:, None, None] - 0.5 * (qC[:, None, :] - 2.0 * cr + qd[:, :, None])
            for ic, ci in enumerate(lane_chs):
                leaf_ll_u[:, ci, :] = lll[ic]

        # 3) Final tree BP
        p_rz_u, path_u, logZ = tree_bp(leaf_ll_u)
        p_u_post = np.exp(logZ - lse(logZ))
        p_rz_post = np.tensordot(p_u_post, p_rz_u, axes=([0], [0]))
        path_post = np.tensordot(p_u_post, path_u, axes=([0], [0]))

        # Update g with standard Kalman (no reset!)
        anc_pos = {c: i for i, c in enumerate(anchor_chs)}
        for ci in range(90):
            if ci not in recv_map:
                self._g_mu[ci] = g_pred_mu[ci]; self._g_cov[ci] = g_pred_cov[ci]
                continue
            ri = recv_map[ci]
            E_cf = sum(p_u_post[u_i] * (path_u[u_i, ci] @ C_flat + field[u_i, ri]) for u_i in range(3))
            if not self._is_lane[ci]:
                idx_it = anc_pos[ci]; pk = anc_pack
            else:
                idx_it = lane_pack_chosen[ci]; pk = lpack
            gc = pk[3][idx_it]
            gm = gc @ (pk[5][idx_it] - pk[4][idx_it] @ E_cf)
            self._g_mu[ci] = gm; self._g_cov[ci] = 0.5 * (gc + gc.T)

        self._p_rz = p_rz_post; self._p_u = p_u_post; self._t += 1

        P = np.zeros((142, 5), dtype=np.float64)
        P[0] = p_rz_post.sum((1, 2, 3)); P[1] = p_rz_post.sum((0, 2, 3))
        P[2] = p_rz_post.sum((0, 1, 3)); P[3] = p_rz_post.sum((0, 1, 2))
        p5 = path_post.reshape(90, 5, 5, 5, 5, 5)
        for n2 in range(4, 16): P[n2] = p5[self._node_chs[n2][0]].sum((0, 1, 3, 4))
        for n3 in range(16, 52): P[n3] = p5[self._node_chs[n3][0]].sum((0, 1, 2, 4))
        P[52:142] = p5.sum((1, 2, 3, 4))
        P = np.maximum(P, 0.0); P /= P.sum(axis=1, keepdims=True)
        # Naive decoded norm ||D||_2
        D = self.decode(P[None], book, kernels)[0]
        A = np.stack([np.hypot(D[:, 0], D[:, 1]), np.hypot(D[:, 2], D[:, 3]), np.hypot(D[:, 4], D[:, 5])], axis=-1)
        return np.ascontiguousarray(P, dtype=np.float64), np.ascontiguousarray(np.clip(A, 0.0, 100.0), dtype=np.float64)
"""


def run_one_control(name, setup_fn):
    out_sub = os.path.join(OUT_DIR, name)
    shutil.rmtree(out_sub, ignore_errors=True)
    os.makedirs(out_sub, exist_ok=True)
    tmp_ws = tempfile.mkdtemp(prefix=f"bme221-{name}-")
    try:
        # Copy starter environment into tmp_ws
        shutil.copytree(os.path.join(TASK_DIR, "environment", "model"), os.path.join(tmp_ws, "model"))
        shutil.copy2(os.path.join(TASK_DIR, "environment", "CONTRACT.md"), os.path.join(tmp_ws, "CONTRACT.md"))
        shutil.copy2(os.path.join(TASK_DIR, "environment", "smoke.py"), os.path.join(tmp_ws, "smoke.py"))
        setup_fn(tmp_ws)

        t0 = time.monotonic()
        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{tmp_ws}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{out_sub}:/logs/verifier",
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=660)
        elapsed = time.monotonic() - t0
        rew = open(os.path.join(out_sub, "reward.txt")).read().strip()
        res = json.load(open(os.path.join(out_sub, "results.json")))
        counts = res["counts"]
        fam_fail = [f"{k}({v['pass']}/{v['total']})" for k, v in res["families"].items() if v["fail"] > 0]
        print(f"[{name:30s}] reward={rew} pass={counts['pass']}/{counts['total']} time={elapsed:.1f}s failed_fams={fam_fail}", flush=True)
        # Print all regime & pooled metrics if present
        for fam_key, fam_lbl in [
            ("F05_regime_drift", "Drift"),
            ("F06_regime_reseating", "Reseating"),
            ("F07_regime_impulses", "Impulses"),
            ("F08_regime_combined", "Combined"),
            ("F09_pooled_sla", "Pooled"),
        ]:
            fam_cases = [c for c in res["cases"] if c["family"] == fam_key and "metrics" in c]
            if fam_cases:
                s_p = " ".join(f"{c['name'].split('_')[1]}={c['metrics']['value']:.4f}({c['metrics']['headroom_pct']:+5.1f}%)" for c in fam_cases)
                print(f"   {fam_lbl:9s}: {s_p}", flush=True)
        return dict(name=name, reward=float(rew), counts=counts, elapsed=elapsed, failed_fams=fam_fail)
    finally:
        shutil.rmtree(tmp_ws, ignore_errors=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    results = []

    # 0. Independent Round 2 Blind Bayesian Reference (MUST PASS 1.0 with >=15% headroom on all 25 SLAs!)
    def setup_blind_ref(ws):
        with open(os.path.join(ws, "model", "norm_ms_quantizer.py"), "wb") as f:
            f.write(PREFIX_BYTES + BLIND_REF_R2_TAIL.encode("utf-8"))
    results.append(run_one_control("ref_blind_bayes", setup_blind_ref))

    # 1. nop
    results.append(run_one_control("ctrl1_nop", lambda ws: None))

    # 2. standalone-bypass (prior-only, ignores EEG waveforms)
    def setup_bypass(ws):
        with open(os.path.join(ws, "model", "norm_ms_quantizer.py"), "wb") as f:
            f.write(PREFIX_BYTES + BYPASS_TAIL.encode("utf-8"))
    results.append(run_one_control("ctrl2_standalone_bypass", setup_bypass))

    # 3. decoupled-static
    def setup_decoupled(ws):
        with open(os.path.join(ws, "model", "norm_ms_quantizer.py"), "wb") as f:
            f.write(PREFIX_BYTES + DECOUPLED_STATIC_TAIL.encode("utf-8"))
    results.append(run_one_control("ctrl3_decoupled_static", setup_decoupled))

    # 4. strong-competent-baseline (our independent strong classical/myopic solver)
    def setup_strong(ws):
        with open(os.path.join(ws, "model", "norm_ms_quantizer.py"), "wb") as f:
            f.write(PREFIX_BYTES + STRONG_COMPETENT_TAIL.encode("utf-8"))
    results.append(run_one_control("ctrl4_strong_competent", setup_strong))

    # 5. archived r1_winner (Round 1 winning strategy)
    def setup_r1(ws):
        src = os.path.join(AUTH_DIR, "a-controls", "r1_winner")
        shutil.copy2(os.path.join(src, "norm_ms_quantizer.py"), os.path.join(ws, "model", "norm_ms_quantizer.py"))
        shutil.copy2(os.path.join(src, "streaming_encoder.py"), os.path.join(ws, "model", "streaming_encoder.py"))
    results.append(run_one_control("ctrl5_archived_r1_winner", setup_r1))

    # 6. archived r0_winner (Round 0 winning strategy)
    def setup_r0(ws):
        src = os.path.join(AUTH_DIR, "a-controls", "r0_winner")
        shutil.copy2(os.path.join(src, "norm_ms_quantizer.py"), os.path.join(ws, "model", "norm_ms_quantizer.py"))
    results.append(run_one_control("ctrl6_archived_r0_winner", setup_r0))

    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("ALL CONTROLS FINISHED.")


if __name__ == "__main__":
    main()

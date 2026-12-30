#!/usr/bin/env python3
"""Build private Role B wrong controls (each preserving the frozen spatial.py prefix)."""
from pathlib import Path

BASE_SPATIAL = Path("/data/shared/benchmarks/bme-bench/tasks/bme-206-neurips-brainpro-process-condition/environment/spatial.py")
OUT_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-206-neurips-brainpro-process-condition/b-controls")

raw = BASE_SPATIAL.read_text(encoding="utf-8")
marker = "    # Extension point\n"
prefix = raw[: raw.index(marker) + len(marker)]

# Common exact adjoint method for controls 3, 4, 5
EXACT_ADJOINT = '''    def adjoint(self, channel_idx, region_idx):
        ch = channel_idx.detach().cpu().numpy()
        reg = region_idx.detach().cpu().numpy()
        W_f = self.fine_grade_spatial_filters.detach().cpu().numpy()
        W_c = self.coarse_grade_spatial_filters.detach().cpu().numpy()
        A = np.array(W_f[ch - 1], dtype=np.float64, copy=True)
        nz = reg != 0
        if np.any(nz):
            uniq, inv, counts = np.unique(reg[nz], return_inverse=True, return_counts=True)
            A[nz] += W_c[uniq[inv] - 1] / counts[inv, None]
        return np.ascontiguousarray(A, dtype=np.float64)
'''

# Control 2: standalone-bypass (ignores coarse bank in adjoint, static ridge inverse in recover)
CTRL2_BODY = '''    def adjoint(self, channel_idx, region_idx):
        # Bypass: ignores coarse regional bank completely
        ch = channel_idx.detach().cpu().numpy()
        W_f = self.fine_grade_spatial_filters.detach().cpu().numpy()
        return np.ascontiguousarray(W_f[ch - 1], dtype=np.float64)

    def recover(self, eeg, visible, fields, dynamics, sigma):
        vis = np.where(visible[:, 0])[0]
        if len(vis) == 0:
            return np.zeros((8, 20), dtype=np.float64)
        A = fields[vis]
        Y = eeg[vis] - np.mean(eeg[vis], axis=1, keepdims=True)
        Z = np.linalg.solve(A.T @ A + 1.0 * np.eye(8), A.T @ Y)
        return np.ascontiguousarray(np.clip(Z, -999.0, 999.0), dtype=np.float64)
'''

# Control 3: decoupled per-frame (exact adjoint, pilot (g,d) + noise filter, per-frame demeaned WLS, no dynamics/tracking)
CTRL3_BODY = EXACT_ADJOINT + '''
    def recover(self, eeg, visible, fields, dynamics, sigma):
        C = fields.shape[0]
        if not hasattr(self, "_c3_init"):
            n = np.arange(20, dtype=np.float64)
            t = (n - 9.5) / 10.0
            self._p0 = 22.0 * np.cos(2.0 * np.pi * 50.0 * n / 200.0) + 18.0 * np.sin(2.0 * np.pi * 80.0 * n / 200.0)
            self._p1 = 22.0 * np.cos(2.0 * np.pi * 50.0 * (n - 1) / 200.0) + 18.0 * np.sin(2.0 * np.pi * 80.0 * (n - 1) / 200.0)
            self._p2 = 22.0 * np.cos(2.0 * np.pi * 50.0 * (n - 2) / 200.0) + 18.0 * np.sin(2.0 * np.pi * 80.0 * (n - 2) / 200.0)
            Q_tr, _ = np.linalg.qr(np.column_stack([np.ones(20), t, t**2]))
            self._P_orth = np.eye(20) - Q_tr @ Q_tr.T
            self._M_orth = [
                np.column_stack([self._P_orth @ self._p0, self._P_orth @ self._p1]),
                np.column_stack([self._P_orth @ self._p1, self._P_orth @ self._p2]),
            ]
            self._pinv_orth = [np.linalg.pinv(M) for M in self._M_orth]
            Q_sig, _ = np.linalg.qr(np.column_stack([
                np.ones(20), t, t**2, t**3,
                np.cos(2*np.pi*10*n/200), np.sin(2*np.pi*10*n/200),
                np.cos(2*np.pi*20*n/200), np.sin(2*np.pi*20*n/200),
                np.cos(2*np.pi*50*n/200), np.sin(2*np.pi*50*n/200),
                np.cos(2*np.pi*80*n/200), np.sin(2*np.pi*80*n/200),
            ]))
            self._P_noise = np.eye(20) - Q_sig @ Q_sig.T
            self._c3_init = True

        vis = np.where(visible[:, 0])[0]
        if len(vis) == 0:
            return np.zeros((8, 20), dtype=np.float64)
        res_n = eeg[vis] @ self._P_noise
        nr = np.sum(res_n**2, axis=1) / (8.0 * (sigma[vis]**2))
        keep = vis[nr <= 3.8]
        if len(keep) < 2:
            keep = vis

        S = eeg[keep] @ self._P_orth
        best_g, best_d, best_rss = np.ones(len(keep)), np.ones(len(keep)), np.full(len(keep), 1e30)
        for seg in (0, 1):
            ab = np.maximum(S @ self._pinv_orth[seg].T, 0.0)
            g = ab[:, 0] + ab[:, 1]
            v = g > 1e-6
            f = np.where(v, np.clip(ab[:, 1] / np.where(v, g, 1.0), 0.0, 1.0), 0.0)
            pred = (g*(1-f))[:, None]*self._M_orth[seg][:, 0] + (g*f)[:, None]*self._M_orth[seg][:, 1]
            rss = np.sum((S - pred)**2, axis=1)
            b = v & (rss < best_rss)
            best_rss, best_g, best_d = np.where(b, rss, best_rss), np.where(b, g, best_g), np.where(b, seg + f, best_d)

        good_mask = (best_g >= 0.62) & (best_g <= 1.42)
        if np.sum(good_mask) >= 2:
            keep, best_g, best_d = keep[good_mask], best_g[good_mask], best_d[good_mask]

        U = np.zeros((len(keep), 20), dtype=np.float64)
        for i, c in enumerate(keep):
            l = min(1, int(np.floor(best_d[i])))
            f = best_d[i] - l
            p_d = ((1-f)*self._p0 + f*self._p1) if l == 0 else ((1-f)*self._p1 + f*self._p2)
            v_c = (eeg[c] - best_g[i]*p_d) / max(best_g[i], 0.5)
            U[i] = v_c - np.mean(v_c)

        # Common average reference + per-frame ridge WLS (no cross-frame state or dynamics)
        w = 1.0 / (sigma[keep]**2)
        w_n = w / w.sum()
        U_c = U - np.sum(w_n[:, None] * U, axis=0, keepdims=True)
        A_k = fields[keep] - np.sum(w_n[:, None] * fields[keep], axis=0, keepdims=True)
        Z = np.linalg.solve((A_k.T * w) @ A_k + 0.02 * np.eye(8), (A_k.T * w) @ U_c)
        return np.ascontiguousarray(np.clip(Z, -999.0, 999.0), dtype=np.float64)
'''

# Control 4: Strong Competent Baseline (bug-free full implementation with exact adjoint,
# noise-subspace fault pre-screen + IRLS, trend-orth + EM pilot (g,d) with resync tracking,
# exact fractional delay, AR(2) dynamics, adaptive blink r_innov_sd, joint within-frame (Z,r,b) MAP smoother,
# propagating diagonal marginal variance across frames instead of full cross-frame covariance!)
CTRL4_BODY = EXACT_ADJOINT + '''
    def _init_c4(self, fields, sigma):
        import math
        self._C = fields.shape[0]
        self._A = np.array(fields, dtype=np.float64, copy=True)
        self._sigma = np.array(sigma, dtype=np.float64, copy=True)
        self._frame_idx = 0
        self._nb = 18 + self._C
        self._dim = self._nb + 180
        from scipy.linalg import cho_factor, cho_solve, solve_triangular
        self._cho_factor = cho_factor
        self._cho_solve = cho_solve
        self._solve_tri = solve_triangular

        n = np.arange(20, dtype=np.float64)
        t = (n - 9.5) / 10.0
        self._p0 = 22.0 * np.cos(2.0 * np.pi * 50.0 * n / 200.0) + 18.0 * np.sin(2.0 * np.pi * 80.0 * n / 200.0)
        self._p1 = 22.0 * np.cos(2.0 * np.pi * 50.0 * (n - 1) / 200.0) + 18.0 * np.sin(2.0 * np.pi * 80.0 * (n - 1) / 200.0)
        self._p2 = 22.0 * np.cos(2.0 * np.pi * 50.0 * (n - 2) / 200.0) + 18.0 * np.sin(2.0 * np.pi * 80.0 * (n - 2) / 200.0)

        Q_tr, _ = np.linalg.qr(np.column_stack([np.ones(20), t, t**2]))
        self._P_orth = np.eye(20) - Q_tr @ Q_tr.T
        self._M_orth = [
            np.column_stack([self._P_orth @ self._p0, self._P_orth @ self._p1]),
            np.column_stack([self._P_orth @ self._p1, self._P_orth @ self._p2]),
        ]
        self._pinv_orth = [np.linalg.pinv(M) for M in self._M_orth]
        self._M_raw = [np.column_stack([self._p0, self._p1]), np.column_stack([self._p1, self._p2])]
        self._pinv_raw = [np.linalg.pinv(M) for M in self._M_raw]

        Q_sig, _ = np.linalg.qr(np.column_stack([
            np.ones(20), t, t**2, t**3,
            np.cos(2*np.pi*10*n/200), np.sin(2*np.pi*10*n/200),
            np.cos(2*np.pi*20*n/200), np.sin(2*np.pi*20*n/200),
            np.cos(2*np.pi*50*n/200), np.sin(2*np.pi*50*n/200),
            np.cos(2*np.pi*80*n/200), np.sin(2*np.pi*80*n/200),
        ]))
        self._P_noise = np.eye(20) - Q_sig @ Q_sig.T

        self._g_est = np.ones(self._C, dtype=np.float64)
        self._d_est = np.ones(self._C, dtype=np.float64)
        self._gd_init = np.zeros(self._C, dtype=bool)
        self._gd_var_g = np.full(self._C, 0.25**2, dtype=np.float64)
        self._gd_var_d = np.full(self._C, 0.7**2, dtype=np.float64)

        self._mu_prev = np.zeros(self._nb, dtype=np.float64)
        self._P_prev_diag = np.empty(self._nb, dtype=np.float64)
        self._P_prev_diag[:18] = 1e-10
        self._P_prev_diag[18:] = 32.0**2

        self._V_mat = np.column_stack([self._A, np.ones(self._C, dtype=np.float64)])
        self._s_idx = np.zeros((22, 9), dtype=np.int64)
        self._s_idx[0, :8], self._s_idx[0, 8] = np.arange(0, 8), 16
        self._s_idx[1, :8], self._s_idx[1, 8] = np.arange(8, 16), 17
        for i in range(20):
            self._s_idx[i + 2, :8] = self._nb + 8*i + np.arange(8)
            self._s_idx[i + 2, 8] = self._nb + 160 + i

        self._next_idx = np.concatenate([
            np.arange(self._nb + 8*18, self._nb + 8*18 + 8),
            np.arange(self._nb + 8*19, self._nb + 8*19 + 8),
            np.array([self._nb + 178, self._nb + 179]),
            np.arange(18, 18 + self._C),
        ])
        self._E_next = np.zeros((self._dim, self._nb), dtype=np.float64)
        self._E_next[self._next_idx, np.arange(self._nb)] = 1.0

        self._z_triples = []
        for k in range(8):
            i0 = np.array([self._nb + 8*i + k for i in range(20)])
            i1 = np.array([8 + k] + [self._nb + 8*(i - 1) + k for i in range(1, 20)])
            i2 = np.array([k, 8 + k] + [self._nb + 8*(i - 2) + k for i in range(2, 20)])
            self._z_triples.append((i0, i1, i2))
        self._r_i0 = np.array([self._nb + 160 + i for i in range(20)])
        self._r_i1 = np.array([17] + [self._nb + 160 + i - 1 for i in range(1, 20)])
        self._r_i2 = np.array([16, 17] + [self._nb + 160 + i - 2 for i in range(2, 20)])

    def _fit_gd_c4(self, sigs, use_orth=True):
        if use_orth:
            S, Ms, pinvs = sigs @ self._P_orth, self._M_orth, self._pinv_orth
        else:
            S, Ms, pinvs = sigs, self._M_raw, self._pinv_raw
        best_g, best_d, best_rss = np.ones(len(sigs)), np.ones(len(sigs)), np.full(len(sigs), 1e30)
        for seg in (0, 1):
            ab = np.maximum(S @ pinvs[seg].T, 0.0)
            g = ab[:, 0] + ab[:, 1]
            v = g > 1e-6
            f = np.where(v, np.clip(ab[:, 1] / np.where(v, g, 1.0), 0.0, 1.0), 0.0)
            pred = (g*(1-f))[:, None]*Ms[seg][:, 0] + (g*f)[:, None]*Ms[seg][:, 1]
            rss = np.sum((S - pred)**2, axis=1)
            b = v & (rss < best_rss)
            best_rss, best_g, best_d = np.where(b, rss, best_rss), np.where(b, g, best_g), np.where(b, seg + f, best_d)
        return best_g, best_d

    def _build_prior_c4(self, dynamics, r_innov_vec):
        C, nb, dim = self._C, self._nb, self._dim
        Q = np.zeros((dim, dim), dtype=np.float64)
        rhs = np.zeros(dim, dtype=np.float64)
        mu0 = self._mu_prev.copy()
        p_diag = self._P_prev_diag.copy()
        if self._frame_idx > 0:
            mu0[18:] *= 0.999
            p_diag[18:] = (0.999**2) * p_diag[18:] + 0.80**2
        inv_p = 1.0 / np.maximum(p_diag, 1e-10)
        Q[np.arange(nb), np.arange(nb)] = inv_p
        rhs[:nb] = inv_p * mu0

        for k in range(8):
            i0, i1, i2 = self._z_triples[k]
            a1, a2, iv = dynamics[0, k], dynamics[1, k], 1.0 / (dynamics[2, k]**2)
            Q[i0, i0] += iv; Q[i1, i1] += iv*a1*a1; Q[i2, i2] += iv*a2*a2
            Q[i0, i1] -= iv*a1; Q[i1, i0] -= iv*a1
            Q[i0, i2] -= iv*a2; Q[i2, i0] -= iv*a2
            Q[i1, i2] += iv*a1*a2; Q[i2, i1] += iv*a1*a2

        iv_r = 1.0 / (r_innov_vec**2)
        i0, i1, i2 = self._r_i0, self._r_i1, self._r_i2
        Q[i0, i0] += iv_r; Q[i1, i1] += iv_r*1.85**2; Q[i2, i2] += iv_r*0.855**2
        Q[i0, i1] -= iv_r*1.85; Q[i1, i0] -= iv_r*1.85
        Q[i0, i2] += iv_r*0.855; Q[i2, i0] += iv_r*0.855
        Q[i1, i2] -= iv_r*1.85*0.855; Q[i2, i1] -= iv_r*1.85*0.855
        return Q, rhs

    def recover(self, eeg, visible, fields, dynamics, sigma):
        import math
        if not hasattr(self, "_C"):
            self._init_c4(fields, sigma)
        C, nb, dim = self._C, self._nb, self._dim

        vis_raw = np.where(visible[:, 0])[0]
        if len(vis_raw) > 0:
            res_n = eeg[vis_raw] @ self._P_noise
            nr = np.sum(res_n**2, axis=1) / (8.0 * (self._sigma[vis_raw]**2))
            vis_idx = vis_raw[nr <= 3.8]
            if len(vis_idx) == 0:
                vis_idx = vis_raw
        else:
            vis_idx = vis_raw

        if self._frame_idx > 0:
            self._gd_var_g += 0.005**2
            self._gd_var_d += 0.009**2

        g_cur, d_cur = self._g_est.copy(), self._d_est.copy()
        is_resync = np.zeros(C, dtype=bool)
        is_fault = np.zeros(C, dtype=bool)

        if len(vis_idx) > 0:
            g0s, d0s = self._fit_gd_c4(eeg[vis_idx], use_orth=True)
            for ik, c in enumerate(vis_idx):
                g0, d0 = float(g0s[ik]), float(d0s[ik])
                if g0 < 0.60 or g0 > 1.45:
                    is_fault[c] = True
                    continue
                if not self._gd_init[c]:
                    g_cur[c], d_cur[c] = np.clip(g0, 0.65, 1.35), np.clip(d0, 0.0, 2.0)
                else:
                    sd_g = math.sqrt(self._gd_var_g[c] + 0.04**2)
                    sd_d = math.sqrt(self._gd_var_d[c] + 0.06**2)
                    if abs(g0 - self._g_est[c]) > 3.5*sd_g or abs(d0 - self._d_est[c]) > 3.5*sd_d:
                        is_resync[c] = True
                        g_cur[c], d_cur[c] = np.clip(g0, 0.65, 1.35), np.clip(d0, 0.0, 2.0)
                    else:
                        kg = self._gd_var_g[c] / (self._gd_var_g[c] + 0.03**2)
                        kd = self._gd_var_d[c] / (self._gd_var_d[c] + 0.04**2)
                        g_cur[c] = np.clip(self._g_est[c] + kg*(g0 - self._g_est[c]), 0.65, 1.35)
                        d_cur[c] = np.clip(self._d_est[c] + kd*(d0 - self._d_est[c]), 0.0, 2.0)

        r_innov_vec = np.full(20, 1.2, dtype=np.float64)
        Q_prior, rhs_prior = self._build_prior_c4(dynamics, r_innov_vec)
        ch_weight = np.ones(C, dtype=np.float64)
        ch_weight[is_fault] = 0.0
        theta = np.zeros(dim, dtype=np.float64)
        L = None

        for it in range(3):
            Q_post, rhs_post = Q_prior.copy(), rhs_prior.copy()
            active = [int(c) for c in vis_idx if ch_weight[c] > 1e-6]
            if len(active) > 0:
                act = np.array(active, dtype=np.int64)
                gc, dc = g_cur[act], d_cur[act]
                lc = np.minimum(1, np.floor(dc).astype(np.int64))
                fc = dc - lc
                inv_var = ch_weight[act] / (self._sigma[act]**2)
                p_del = np.where(lc[:, None] == 0,
                                 (1-fc[:, None])*self._p0 + fc[:, None]*self._p1,
                                 (1-fc[:, None])*self._p1 + fc[:, None]*self._p2)
                Y_act = eeg[act] - gc[:, None]*p_del
                V_act = self._V_mat[act]
                b_indices = 18 + act
                Q_post[b_indices, b_indices] += 20.0*inv_var
                rhs_post[b_indices] += inv_var*np.sum(Y_act, axis=1)
                wA_all, wB_all = gc*(1-fc), gc*fc
                for l_val in (0, 1):
                    il = np.where(lc == l_val)[0]
                    if len(il) == 0: continue
                    act_l, b_l, V_l, iv_l, wA_l, wB_l, Y_l = act[il], 18+act[il], V_act[il], inv_var[il], wA_all[il], wB_all[il], Y_act[il]
                    G_AA = (V_l.T * (iv_l*wA_l*wA_l)) @ V_l
                    G_BB = (V_l.T * (iv_l*wB_l*wB_l)) @ V_l
                    G_AB = (V_l.T * (iv_l*wA_l*wB_l)) @ V_l
                    C_Ab, C_Bb = (iv_l*wA_l)[:, None]*V_l, (iv_l*wB_l)[:, None]*V_l
                    rA, rB = (Y_l*(iv_l*wA_l)[:, None]).T @ V_l, (Y_l*(iv_l*wB_l)[:, None]).T @ V_l
                    for n_i in range(20):
                        tA, tB = n_i + 2 - l_val, n_i + 1 - l_val
                        uA, uB = (self._frame_idx > 0) or (tA >= 2), (self._frame_idx > 0) or (tB >= 2)
                        if uA:
                            iA = self._s_idx[tA]; Q_post[np.ix_(iA, iA)] += G_AA; Q_post[np.ix_(iA, b_l)] += C_Ab.T; Q_post[np.ix_(b_l, iA)] += C_Ab; rhs_post[iA] += rA[n_i]
                        if uB:
                            iB = self._s_idx[tB]; Q_post[np.ix_(iB, iB)] += G_BB; Q_post[np.ix_(iB, b_l)] += C_Bb.T; Q_post[np.ix_(b_l, iB)] += C_Bb; rhs_post[iB] += rB[n_i]
                        if uA and uB:
                            Q_post[np.ix_(iA, iB)] += G_AB; Q_post[np.ix_(iB, iA)] += G_AB.T
            L = np.linalg.cholesky(0.5*(Q_post + Q_post.T) + 1e-10*np.eye(dim))
            theta = self._cho_solve((L, True), rhs_post)

            if it < 2:
                r_vec = np.concatenate([[theta[16], theta[17]], theta[nb+160:nb+180]])
                r_in = np.abs(r_vec[2:] - 1.85*r_vec[1:-1] + 0.855*r_vec[:-2])
                new_r = np.maximum(0.90, np.minimum(15.0, r_in*1.35))
                if np.any(np.abs(new_r - r_innov_vec) > 0.25):
                    r_innov_vec = new_r
                    Q_prior, rhs_prior = self._build_prior_c4(dynamics, r_innov_vec)
                Z_all = np.zeros((8, 22))
                Z_all[:, 0], Z_all[:, 1] = theta[0:8], theta[8:16]
                Z_all[:, 2:] = theta[nb:nb+160].reshape(20, 8).T
                b_est = theta[18:18+C]
                U_no_p = self._A @ Z_all + r_vec[None, :]
                if self._frame_idx == 0: U_no_p[:, :2] = 0.0
                cand = [int(c) for c in vis_idx if not is_fault[c]]
                if len(cand) > 0:
                    ca = np.array(cand, dtype=np.int64)
                    dc = d_cur[ca]; lc = np.minimum(1, np.floor(dc).astype(np.int64)); fc = dc - lc
                    idx_n = np.arange(20) + 2
                    u_del = np.array([(1-fc[i])*U_no_p[c, idx_n-lc[i]] + fc[i]*U_no_p[c, idx_n-lc[i]-1] for i, c in enumerate(ca)])
                    g_refs, d_refs = self._fit_gd_c4(eeg[ca] - b_est[ca, None] - g_cur[ca, None]*u_del, use_orth=False)
                    for i, c in enumerate(ca):
                        gr, dr = float(g_refs[i]), float(d_refs[i])
                        if gr < 0.62 or gr > 1.40:
                            ch_weight[c] = 0.0; is_fault[c] = True; continue
                        rg2, rd2 = (self._sigma[c]/90.0)**2, (self._sigma[c]/70.0)**2
                        if (not self._gd_init[c]) or is_resync[c]:
                            gn, dn = np.clip(gr, 0.65, 1.35), np.clip(dr, 0.0, 2.0)
                        else:
                            if abs(gr-self._g_est[c]) > 4.0*math.sqrt(self._gd_var_g[c]+rg2) or abs(dr-self._d_est[c]) > 4.0*math.sqrt(self._gd_var_d[c]+rd2):
                                is_resync[c] = True; gn, dn = np.clip(gr, 0.65, 1.35), np.clip(dr, 0.0, 2.0)
                            else:
                                kg = self._gd_var_g[c]/(self._gd_var_g[c]+rg2); kd = self._gd_var_d[c]/(self._gd_var_d[c]+rd2)
                                gn = np.clip(self._g_est[c]+kg*(gr-self._g_est[c]), 0.65, 1.35)
                                dn = np.clip(self._d_est[c]+kd*(dr-self._d_est[c]), 0.0, 2.0)
                        g_cur[c], d_cur[c] = gn, dn
                        ln = min(1, int(math.floor(dn))); fn = dn - ln
                        ud = (1-fn)*U_no_p[c, idx_n-ln] + fn*U_no_p[c, idx_n-ln-1]
                        pd = ((1-fn)*self._p0 + fn*self._p1) if ln == 0 else ((1-fn)*self._p1 + fn*self._p2)
                        chi2 = float(np.mean(((eeg[c] - (gn*(ud+pd) + b_est[c])) / self._sigma[c])**2))
                        ch_weight[c] = 0.0 if chi2 > 4.0 else (1.0 if chi2 <= 2.2 else (2.2/chi2)**2)

        Linv_E = self._solve_tri(L, self._E_next, lower=True, check_finite=False)
        self._mu_prev = theta[self._next_idx].copy()
        # Diagonal marginal covariance propagation ONLY (drops cross-frame b-Z-r off-diagonals!)
        self._P_prev_diag = np.sum(Linv_E**2, axis=0)

        for c in vis_idx:
            if ch_weight[c] > 0.5:
                self._g_est[c], self._d_est[c], self._gd_init[c] = g_cur[c], d_cur[c], True
                rg2, rd2 = (self._sigma[c]/90.0)**2, (self._sigma[c]/70.0)**2
                if is_resync[c]:
                    self._gd_var_g[c], self._gd_var_d[c] = rg2, rd2
                else:
                    self._gd_var_g[c] = (self._gd_var_g[c]*rg2)/(self._gd_var_g[c]+rg2)
                    self._gd_var_d[c] = (self._gd_var_d[c]*rd2)/(self._gd_var_d[c]+rd2)

        self._frame_idx += 1
        return np.ascontiguousarray(np.clip(theta[nb:nb+160].reshape(20, 8).T, -999.0, 999.0), dtype=np.float64)
'''

# Control 5: Round-0 winning strategy adapted to streaming 20-sample frames
# (AR(2) smoother + common reference + gain estimation + held-out packet downweighting,
#  NO pilot-tone demodulation, NO fractional delay inversion, NO per-channel drifting baseline state)
CTRL5_BODY = EXACT_ADJOINT + '''
    def recover(self, eeg, visible, fields, dynamics, sigma):
        C = fields.shape[0]
        if not hasattr(self, "_r0_init"):
            self._r0_g = np.ones(C, dtype=np.float64)
            self._r0_mu = np.zeros(18, dtype=np.float64)
            self._r0_P = np.eye(18, dtype=np.float64) * 1e-8
            self._r0_V = np.column_stack([fields, np.ones(C, dtype=np.float64)])
            self._r0_init = True

        # Demean each visible packet (Round-0 assumed no baseline drift / no pilot / zero delay)
        vis = np.where(visible[:, 0])[0]
        dim = 18 + 180
        Q = np.zeros((dim, dim), dtype=np.float64)
        rhs = np.zeros(dim, dtype=np.float64)
        L0 = np.linalg.cholesky(0.5*(self._r0_P + self._r0_P.T) + 1e-10*np.eye(18))
        P0_inv = np.linalg.solve(L0.T, np.linalg.solve(L0, np.eye(18)))
        Q[:18, :18] = P0_inv
        rhs[:18] = P0_inv @ self._r0_mu

        for k in range(8):
            i0 = np.array([18 + 8*i + k for i in range(20)])
            i1 = np.array([8 + k] + [18 + 8*(i - 1) + k for i in range(1, 20)])
            i2 = np.array([k, 8 + k] + [18 + 8*(i - 2) + k for i in range(2, 20)])
            a1, a2, iv = dynamics[0, k], dynamics[1, k], 1.0 / (dynamics[2, k]**2)
            Q[i0, i0] += iv; Q[i1, i1] += iv*a1*a1; Q[i2, i2] += iv*a2*a2
            Q[i0, i1] -= iv*a1; Q[i1, i0] -= iv*a1
            Q[i0, i2] -= iv*a2; Q[i2, i0] -= iv*a2
            Q[i1, i2] += iv*a1*a2; Q[i2, i1] += iv*a1*a2

        iv_r = 1.0 / (2.0**2)
        ri0 = np.array([18 + 160 + i for i in range(20)])
        ri1 = np.array([17] + [18 + 160 + i - 1 for i in range(1, 20)])
        ri2 = np.array([16, 17] + [18 + 160 + i - 2 for i in range(2, 20)])
        Q[ri0, ri0] += iv_r; Q[ri1, ri1] += iv_r*1.85**2; Q[ri2, ri2] += iv_r*0.855**2
        Q[ri0, ri1] -= iv_r*1.85; Q[ri1, ri0] -= iv_r*1.85
        Q[ri0, ri2] += iv_r*0.855; Q[ri2, ri0] += iv_r*0.855
        Q[ri1, ri2] -= iv_r*1.85*0.855; Q[ri2, ri1] -= iv_r*1.85*0.855

        w_ch = np.ones(len(vis), dtype=np.float64)
        Y_dm = eeg[vis] - np.mean(eeg[vis], axis=1, keepdims=True) if len(vis) > 0 else np.zeros((0, 20))
        theta = np.zeros(dim, dtype=np.float64)
        L = None
        for it in range(2):
            Qp, rhsp = Q.copy(), rhs.copy()
            if len(vis) > 0:
                iv = w_ch / (sigma[vis]**2 + 4.0)
                V_v = self._r0_V[vis] * self._r0_g[vis, None]
                G = (V_v.T * iv) @ V_v
                for n_i in range(20):
                    idx_s = np.concatenate([18 + 8*n_i + np.arange(8), [18 + 160 + n_i]])
                    Qp[np.ix_(idx_s, idx_s)] += G
                    rhsp[idx_s] += V_v.T @ (iv * Y_dm[:, n_i])
            L = np.linalg.cholesky(0.5*(Qp + Qp.T) + 1e-10*np.eye(dim))
            theta = np.linalg.solve(L.T, np.linalg.solve(L, rhsp))
            if it == 0 and len(vis) > 0:
                Z_f = theta[18:178].reshape(20, 8).T
                r_f = theta[178:198]
                pred = (fields[vis] @ Z_f + r_f[None, :])
                pred -= pred.mean(axis=1, keepdims=True)
                # Held-out / Huber weight update
                err = np.mean(((Y_dm - self._r0_g[vis, None]*pred) / np.maximum(sigma[vis, None], 1.0))**2, axis=1)
                w_ch = np.where(err > 9.0, 0.05, np.where(err > 3.0, 3.0 / err, 1.0))

        next_idx = np.concatenate([np.arange(18+8*18, 18+8*18+8), np.arange(18+8*19, 18+8*19+8), [18+178, 18+179]])
        E_next = np.zeros((dim, 18))
        E_next[next_idx, np.arange(18)] = 1.0
        Linv_E = np.linalg.solve(L, E_next)
        self._r0_mu = theta[next_idx].copy()
        self._r0_P = Linv_E.T @ Linv_E
        return np.ascontiguousarray(np.clip(theta[18:178].reshape(20, 8).T, -999.0, 999.0), dtype=np.float64)
'''

controls = {
    "ctrl2_standalone_bypass.py": prefix + CTRL2_BODY,
    "ctrl3_decoupled_per_frame.py": prefix + CTRL3_BODY,
    "ctrl4_strong_competent_baseline.py": prefix + CTRL4_BODY,
    "ctrl5_round0_adapted.py": prefix + CTRL5_BODY,
}
for fname, content in controls.items():
    p = OUT_DIR / fname
    p.write_text(content, encoding="utf-8")
    print(f"Wrote {p} ({len(content)} bytes)")

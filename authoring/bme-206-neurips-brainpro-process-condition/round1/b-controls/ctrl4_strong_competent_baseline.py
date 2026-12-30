import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import numpy as np


class SpatialLearner(nn.Module):
    """
    Extract coarse-to-fine spatial information from EEG
    """

    def __init__(self, C, R, K_fine, K_coarse, dim):
        super().__init__()
        self.fine_grade_spatial_filters = nn.Parameter(torch.FloatTensor(C, K_fine), requires_grad=True)
        nn.init.xavier_uniform_(self.fine_grade_spatial_filters)
        self.coarse_grade_spatial_filters = nn.Parameter(torch.FloatTensor(R, K_coarse), requires_grad=True)
        nn.init.xavier_uniform_(self.coarse_grade_spatial_filters)
        self.activation_fine = nn.Sequential(
            nn.GELU(),
            nn.GroupNorm(4, K_fine)
        )
        self.activation_coarse = nn.Sequential(
            nn.GELU(),
            nn.GroupNorm(4, K_coarse)
        )

    def coarse_grade_spatial_learning(self, features, region_idx):
        """
            features: (B, N, D) tensor of batch x N samples x D features
            region_idx: (N,)  tensor of integer region labels (any integers)
            returns:   (B, K_coarse, D) regional bank output
        """
        # remove the "Z" channels
        idx_keep = region_idx != 0
        features = features[:, idx_keep]
        region_idx = region_idx[idx_keep]

        # 1) remap arbitrary labels to [0..R-1]
        unique_region, inv = torch.unique(region_idx, return_inverse=True)
        #   unique_region.shape == (R,), inv.shape == (N,) with values in [0..R-1]

        # 2) make N×R one-hot
        one_hot = F.one_hot(inv, num_classes=unique_region.size(0)).to(features.dtype)  # -> (N, R)

        # 3) sum features into each region: (R, C) x (B, C, D) -> (B, R, D)
        sums = torch.matmul(one_hot.t(), features)

        # 4) counts per region: (N,R).sum(dim=0) -> (R,)
        counts = one_hot.sum(dim=0).unsqueeze(1)  # (R,1)

        # 5) means: (R,D)
        means = sums / counts

        # retrieval coarse-grade spatial kernels and do filtering: (K, R) X (B, R, D) -> (B, K, D)
        output = self.activation_coarse(torch.matmul(self.coarse_grade_spatial_filters[unique_region - 1].T, means))

        return output

    def fine_grade_spatial_learning(self, features, channel_idx):
        # retrieval fine-grade spatial kernels and do filtering: (K, C) X (B, C, D) -> (B, K, D)
        output = self.activation_fine(torch.matmul(self.fine_grade_spatial_filters[channel_idx - 1].T, features))
        return output

    def forward(self, x, channel_idx, region_idx, **kwargs):
        # x: B, K, C, T
        B, K, C, T = x.size()
        x = rearrange(x, 'B K C T -> B C (K T)')
        x_coarse = self.coarse_grade_spatial_learning(
            features=x, region_idx=region_idx
        )
        x_coarse = rearrange(x_coarse, 'B S (K T) -> B (S K) T', K=K, T=T)
        x_fine = self.fine_grade_spatial_learning(
            features=x, channel_idx=channel_idx
        )
        x_fine = rearrange(x_fine, 'B S (K T) -> B (S K) T', K=K, T=T)
        x = torch.cat((x_coarse, x_fine), dim=1)  # -> (B, 2*S*K, T)
        return x


    # Extension point
    def adjoint(self, channel_idx, region_idx):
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

"""Private Role B wrong-control implementations (kept strictly under authoring/.../b-controls/)."""

from pathlib import Path

ENV_NNETS = Path("/data/shared/benchmarks/bme-bench/tasks/bme-246-icml-scalable-single-cell-gene-exp/environment/nnets.py").read_text()
PREFIX = ENV_NNETS[:ENV_NNETS.index("    def reconstruct(")]


CTRL_1_NOP = ENV_NNETS

CTRL_2_STANDALONE_BYPASS = PREFIX + '''    def reconstruct(self, head, latent, genes, assay):
        """Compilable bypass returning valid probabilities without executing decoder or count head."""
        n = int(assay["counts"].shape[0])
        w = torch.full((n, 15), 1.0 / 15.0, dtype=torch.float64)
        f = torch.full((n,), 0.25, dtype=torch.float64)
        return w, f
'''

CTRL_3_DECOUPLED_NAIVE = PREFIX + '''    def reconstruct(self, head, latent, genes, assay):
        """Single-cell NB likelihood with spike efficiency; ignores lane swaps, lots, and spatial tracks."""
        import panel
        with torch.no_grad():
            P, theta_full = panel.profiles(self, head, latent, genes)
        theta = theta_full[0]
        counts = assay["counts"]
        depth = assay["depth"]
        ambient = assay["ambient"]
        spike = assay["spike"].to(torch.float64)
        exposure = float(assay["exposure"])

        N = counts.shape[0]
        meas = counts[0] >= 0
        e_hat = ((spike + 1.0) / (exposure + 1.0)).clamp(0.05, 20.0)

        f_grid = torch.linspace(0.02, 0.88, 15, dtype=torch.float64)
        Pm = P[:, meas]
        am = ambient[meas]
        th = theta[meas]
        em = e_hat[meas]
        xm = counts[:, meas].to(torch.float64)

        # comp: [15, K_f, M]
        comp = ((1.0 - f_grid[None, :, None]) * Pm[:, None, :] + f_grid[None, :, None] * am[None, None, :]).clamp_min(1e-12)
        sc_comp = em[None, None, :] * comp

        w_out = torch.empty((N, 15), dtype=torch.float64)
        f_out = torch.empty((N,), dtype=torch.float64)
        bs = 256
        log_th = torch.log(th)
        for s0 in range(0, N, bs):
            s1 = min(N, s0 + bs)
            mu = depth[s0:s1, None, None, None] * sc_comp[None, :, :, :]
            ltm = torch.log(th[None, None, None, :] + mu)
            ll = (th[None, None, None, :] * (log_th[None, None, None, :] - ltm)
                  + xm[s0:s1, None, None, :] * (torch.log(mu.clamp_min(1e-12)) - ltm)).sum(dim=-1)
            ll = ll - ll.amax(dim=(1, 2), keepdim=True)
            q = torch.exp(ll)
            q = q / q.sum(dim=(1, 2), keepdim=True)
            w_out[s0:s1] = q.sum(dim=2)
            f_out[s0:s1] = (q.sum(dim=1) * f_grid[None, :]).sum(dim=1)
        w_out = (w_out / w_out.sum(dim=1, keepdim=True)).clamp(0.0, 1.0)
        w_out = w_out / w_out.sum(dim=1, keepdim=True)
        return w_out, f_out.clamp(0.0, 1.0)
'''

CTRL_4_STRONG_BASELINE = PREFIX + '''    def reconstruct(self, head, latent, genes, assay):
        """Competent decoupled solver: tag-HMM lane unmixing + NB + 3-track HMM BP, no spatial-s coupling or 3-lot EM."""
        import math
        import numpy as np
        import panel

        with torch.no_grad():
            P_t, theta_t = panel.profiles(self, head, latent, genes)
        P = P_t.detach().cpu().numpy()
        theta = theta_t[0].detach().cpu().numpy()

        counts = assay["counts"].detach().cpu().numpy()
        depth = assay["depth"].detach().cpu().numpy()
        ambient = assay["ambient"].detach().cpu().numpy()
        spike = assay["spike"].detach().cpu().numpy()
        exposure = float(assay["exposure"])
        paths = assay["paths"].detach().cpu().numpy()
        pairs = assay["pairs"].detach().cpu().numpy()
        band = assay["band"].detach().cpu().numpy()
        tags = assay["tags"].detach().cpu().numpy()

        N, G = counts.shape
        C, L, _ = pairs.shape
        meas = counts[0] >= 0
        idx_m0 = np.where(meas & (band == 0))[0]
        idx_m1 = np.where(meas & (band == 1))[0]

        K_f = 15
        f_grid = np.linspace(0.02, 0.88, K_f)
        comp = np.maximum(
            (1.0 - f_grid[None, :, None]) * P[:, None, :]
            + f_grid[None, :, None] * ambient[None, None, :],
            1e-12,
        )
        e_hat = np.clip((spike + 2.0) / (exposure + 2.0), 0.05, 20.0)

        def hmm_fb(log_emit, log_trans, log_init):
            B_, L_, K_ = log_emit.shape
            alpha = np.empty_like(log_emit)
            alpha[:, 0, :] = log_init[None, :] + log_emit[:, 0, :]
            for t in range(1, L_):
                m = alpha[:, t - 1, :, None] + log_trans[None, :, :]
                mx = m.max(axis=1)
                alpha[:, t, :] = mx + np.log(np.exp(m - mx[:, None, :]).sum(axis=1)) + log_emit[:, t, :]
            beta = np.zeros_like(log_emit)
            for t in range(L_ - 2, -1, -1):
                m = log_trans[None, :, :] + (log_emit[:, t + 1, :] + beta[:, t + 1, :])[:, None, :]
                mx = m.max(axis=2)
                beta[:, t, :] = mx + np.log(np.exp(m - mx[:, :, None]).sum(axis=2))
            lp = alpha + beta
            lp -= lp.max(axis=2, keepdims=True)
            post = np.exp(lp)
            post /= post.sum(axis=2, keepdims=True)
            lc = (alpha - log_emit) + beta
            lc -= lc.max(axis=2, keepdims=True)
            lc -= np.log(np.exp(lc).sum(axis=2, keepdims=True))
            xi = np.zeros((K_, K_), dtype=np.float64)
            for t in range(L_ - 1):
                m = alpha[:, t, :, None] + log_trans[None, :, :] + (log_emit[:, t + 1, :] + beta[:, t + 1, :])[:, None, :]
                mx = m.max(axis=(1, 2), keepdims=True)
                e = np.exp(m - mx)
                e /= e.sum(axis=(1, 2), keepdims=True)
                xi += e.sum(axis=0)
            return post, lc, xi

        # Stage 1: tag-only EM HMM per band for lane orientations
        tag_llr = (tags[:, :, :, 0] - tags[:, :, :, 1]) * math.log(0.84 / 0.16)
        p_s = []
        for b_idx in range(2):
            q_f = 0.10
            le = np.stack([0.5 * tag_llr[:, :, b_idx], -0.5 * tag_llr[:, :, b_idx]], axis=-1)
            for _ in range(3):
                lt = np.log([[1.0 - q_f, q_f], [q_f, 1.0 - q_f]])
                pb, _, xi = hmm_fb(le, lt, np.log([0.5, 0.5]))
                q_f = float(np.clip((xi[0, 1] + xi[1, 0] + 0.5) / (xi.sum() + 2.0), 0.01, 0.49))
            p_s.append(pb[:, :, 0])

        p0_idx, p1_idx = pairs[:, :, 0], pairs[:, :, 1]
        pair_depth = depth[p0_idx]

        def band_ll(x_mat, idx_b):
            if len(idx_b) == 0:
                return np.zeros((C, L, 15, K_f), dtype=np.float64)
            th = theta[idx_b]
            log_th = np.log(th)
            sc_cp = e_hat[idx_b][None, None, :] * comp[:, :, idx_b]
            out = np.empty((C, L, 15, K_f), dtype=np.float64)
            for c in range(C):
                for t0 in range(0, L, 32):
                    t1 = min(L, t0 + 32)
                    mu = pair_depth[c, t0:t1, None, None, None] * sc_cp[None, :, :, :]
                    xc = x_mat[c, t0:t1, None, None, :]
                    ltm = np.log(th[None, None, None, :] + mu)
                    out[c, t0:t1] = (th * (log_th - ltm) + xc * (np.log(np.maximum(mu, 1e-12)) - ltm)).sum(axis=-1)
            return out

        ll_a0_b0 = band_ll(counts[p0_idx][:, :, idx_m0], idx_m0)
        ll_a1_b0 = band_ll(counts[p1_idx][:, :, idx_m0], idx_m0)
        ll_a0_b1 = band_ll(counts[p0_idx][:, :, idx_m1], idx_m1)
        ll_a1_b1 = band_ll(counts[p1_idx][:, :, idx_m1], idx_m1)

        p00, p10 = p_s[0], p_s[1]
        ll_cell = np.empty((N, 15, K_f), dtype=np.float64)
        ll_cell[p0_idx] = (
            p00[:, :, None, None] * ll_a0_b0 + (1.0 - p00)[:, :, None, None] * ll_a1_b0
            + p10[:, :, None, None] * ll_a0_b1 + (1.0 - p10)[:, :, None, None] * ll_a1_b1
        )
        ll_cell[p1_idx] = (
            p00[:, :, None, None] * ll_a1_b0 + (1.0 - p00)[:, :, None, None] * ll_a0_b0
            + p10[:, :, None, None] * ll_a1_b1 + (1.0 - p10)[:, :, None, None] * ll_a0_b1
        )

        # Stage 2: 3-track HMM BP with EM transition updates
        ll_53f = ll_cell.reshape(N, 5, 3, K_f)
        log_cav_l = np.full((N, 5), -math.log(5.0))
        log_cav_r = np.full((N, 3), -math.log(3.0))
        log_cav_f = np.full((N, K_f), -math.log(K_f))
        pi_l = np.ones(5) / 5.0
        T_l = np.full((5, 5), 0.15 / 4.0); np.fill_diagonal(T_l, 0.85)
        pi_r = np.ones(3) / 3.0
        T_r = np.full((3, 3), 0.15 / 2.0); np.fill_diagonal(T_r, 0.85)
        df = np.abs(f_grid[:, None] - f_grid[None, :])
        T_f = 0.92 * np.exp(-0.5 * (df / 0.10) ** 2)
        T_f /= T_f.sum(axis=1, keepdims=True)
        T_f = 0.94 * T_f + 0.06 / K_f

        for _ in range(3):
            tmp = ll_53f + log_cav_r[:, None, :, None] + log_cav_f[:, None, None, :]
            mx = tmp.max(axis=(2, 3))
            emit_l = mx + np.log(np.exp(tmp - mx[:, :, None, None]).sum(axis=(2, 3)))
            post_l, cav_l, xi_l = hmm_fb(emit_l[paths[0]], np.log(np.maximum(T_l, 1e-12)), np.log(np.maximum(pi_l, 1e-12)))
            log_cav_l[paths[0].ravel()] = cav_l.reshape(N, 5)

            tmp = ll_53f + log_cav_l[:, :, None, None] + log_cav_f[:, None, None, :]
            mx = tmp.max(axis=(1, 3))
            emit_r = mx + np.log(np.exp(tmp - mx[:, None, :, None]).sum(axis=(1, 3)))
            post_r, cav_r, xi_r = hmm_fb(emit_r[paths[1]], np.log(np.maximum(T_r, 1e-12)), np.log(np.maximum(pi_r, 1e-12)))
            log_cav_r[paths[1].ravel()] = cav_r.reshape(N, 3)

            tmp = ll_53f + log_cav_l[:, :, None, None] + log_cav_r[:, None, :, None]
            mx = tmp.max(axis=(1, 2))
            emit_f = mx + np.log(np.exp(tmp - mx[:, None, None, :]).sum(axis=(1, 2)))
            _, cav_f, _ = hmm_fb(emit_f[paths[2]], np.log(T_f), np.full(K_f, -math.log(K_f)))
            log_cav_f[paths[2].ravel()] = cav_f.reshape(N, K_f)

            pi_l = post_l.reshape(N, 5).mean(axis=0) + 0.02
            pi_l /= pi_l.sum()
            stay_l = float(np.clip((np.trace(xi_l) + 2.0) / (xi_l.sum() + 4.0), 0.25, 0.98))
            T_l = np.repeat(pi_l[None, :], 5, axis=0)
            np.fill_diagonal(T_l, 0.0)
            T_l = T_l / np.maximum(T_l.sum(axis=1, keepdims=True), 1e-12) * (1.0 - stay_l)
            np.fill_diagonal(T_l, stay_l)

            pi_r = post_r.reshape(N, 3).mean(axis=0) + 0.02
            pi_r /= pi_r.sum()
            stay_r = float(np.clip((np.trace(xi_r) + 2.0) / (xi_r.sum() + 4.0), 0.25, 0.98))
            T_r = np.repeat(pi_r[None, :], 3, axis=0)
            np.fill_diagonal(T_r, 0.0)
            T_r = T_r / np.maximum(T_r.sum(axis=1, keepdims=True), 1e-12) * (1.0 - stay_r)
            np.fill_diagonal(T_r, stay_r)

        lj = (ll_53f + log_cav_l[:, :, None, None] + log_cav_r[:, None, :, None] + log_cav_f[:, None, None, :]).reshape(N, 15, K_f)
        lj -= lj.max(axis=(1, 2), keepdims=True)
        q = np.exp(lj)
        q /= q.sum(axis=(1, 2), keepdims=True)
        w = q.sum(axis=2)
        w /= w.sum(axis=1, keepdims=True)
        f = (q.sum(axis=1) * f_grid[None, :]).sum(axis=1)
        return torch.from_numpy(np.clip(w, 0.0, 1.0)), torch.from_numpy(np.clip(f, 0.0, 1.0))
'''

CTRL_5_JOINT_NO_LOT = PREFIX + '''    def reconstruct(self, head, latent, genes, assay):
        """Ultra-strong ablation: full joint orientation+spatial+ambient+efficiency EM, omitting ONLY 3-lot clustering."""
        import math
        import numpy as np
        import panel

        with torch.no_grad():
            P_t, theta_t = panel.profiles(self, head, latent, genes)
        P = P_t.detach().cpu().numpy()
        theta = theta_t[0].detach().cpu().numpy()

        counts = assay["counts"].detach().cpu().numpy()
        depth = assay["depth"].detach().cpu().numpy()
        ambient = assay["ambient"].detach().cpu().numpy()
        spike = assay["spike"].detach().cpu().numpy()
        exposure = float(assay["exposure"])
        paths = assay["paths"].detach().cpu().numpy()
        pairs = assay["pairs"].detach().cpu().numpy()
        band = assay["band"].detach().cpu().numpy()
        tags = assay["tags"].detach().cpu().numpy()

        N, G = counts.shape
        C, L, _ = pairs.shape
        meas = counts[0] >= 0
        idx_m = np.where(meas)[0]
        idx_m0 = np.where(meas & (band == 0))[0]
        idx_m1 = np.where(meas & (band == 1))[0]

        K_f = 15
        f_grid = np.linspace(0.02, 0.88, K_f)
        comp = np.maximum(
            (1.0 - f_grid[None, :, None]) * P[:, None, :]
            + f_grid[None, :, None] * ambient[None, None, :],
            1e-12,
        )
        e_hat = np.clip((spike + 2.0) / (exposure + 2.0), 0.05, 20.0)

        def hmm_fb(log_emit, log_trans, log_init):
            B_, L_, K_ = log_emit.shape
            alpha = np.empty_like(log_emit)
            alpha[:, 0, :] = log_init[None, :] + log_emit[:, 0, :]
            for t in range(1, L_):
                m = alpha[:, t - 1, :, None] + log_trans[None, :, :]
                mx = m.max(axis=1)
                alpha[:, t, :] = mx + np.log(np.exp(m - mx[:, None, :]).sum(axis=1)) + log_emit[:, t, :]
            beta = np.zeros_like(log_emit)
            for t in range(L_ - 2, -1, -1):
                m = log_trans[None, :, :] + (log_emit[:, t + 1, :] + beta[:, t + 1, :])[:, None, :]
                mx = m.max(axis=2)
                beta[:, t, :] = mx + np.log(np.exp(m - mx[:, :, None]).sum(axis=2))
            lp = alpha + beta
            lp -= lp.max(axis=2, keepdims=True)
            post = np.exp(lp)
            post /= post.sum(axis=2, keepdims=True)
            lc = (alpha - log_emit) + beta
            lc -= lc.max(axis=2, keepdims=True)
            lc -= np.log(np.exp(lc).sum(axis=2, keepdims=True))
            xi = np.zeros((K_, K_), dtype=np.float64)
            for t in range(L_ - 1):
                m = alpha[:, t, :, None] + log_trans[None, :, :] + (log_emit[:, t + 1, :] + beta[:, t + 1, :])[:, None, :]
                mx = m.max(axis=(1, 2), keepdims=True)
                e = np.exp(m - mx)
                e /= e.sum(axis=(1, 2), keepdims=True)
                xi += e.sum(axis=0)
            return post, lc, xi

        tag_llr = (tags[:, :, :, 0] - tags[:, :, :, 1]) * math.log(0.84 / 0.16)
        q_flip = np.array([0.10, 0.10])
        log_cav_l = np.full((N, 5), -math.log(5.0))
        log_cav_r = np.full((N, 3), -math.log(3.0))
        log_cav_f = np.full((N, K_f), -math.log(K_f))
        pi_l = np.ones(5) / 5.0
        T_l = np.full((5, 5), 0.15 / 4.0); np.fill_diagonal(T_l, 0.85)
        pi_r = np.ones(3) / 3.0
        T_r = np.full((3, 3), 0.15 / 2.0); np.fill_diagonal(T_r, 0.85)
        df = np.abs(f_grid[:, None] - f_grid[None, :])
        T_f = 0.92 * np.exp(-0.5 * (df / 0.10) ** 2)
        T_f /= T_f.sum(axis=1, keepdims=True)
        T_f = 0.94 * T_f + 0.06 / K_f

        p0_idx, p1_idx = pairs[:, :, 0], pairs[:, :, 1]
        pair_depth = depth[p0_idx]
        x0_b0 = counts[p0_idx][:, :, idx_m0]
        x1_b0 = counts[p1_idx][:, :, idx_m0]
        x0_b1 = counts[p0_idx][:, :, idx_m1]
        x1_b1 = counts[p1_idx][:, :, idx_m1]
        pos_b0 = np.searchsorted(idx_m, idx_m0)
        pos_b1 = np.searchsorted(idx_m, idx_m1)

        n_iter = 2 if N >= 4096 else 4
        for it in range(n_iter):
            def band_ll(x_mat, idx_b):
                if len(idx_b) == 0:
                    return np.zeros((C, L, 15, K_f), dtype=np.float64)
                th = theta[idx_b]
                log_th = np.log(th)
                sc_cp = e_hat[idx_b][None, None, :] * comp[:, :, idx_b]
                out = np.empty((C, L, 15, K_f), dtype=np.float64)
                for c in range(C):
                    for t0 in range(0, L, 32):
                        t1 = min(L, t0 + 32)
                        mu = pair_depth[c, t0:t1, None, None, None] * sc_cp[None, :, :, :]
                        xc = x_mat[c, t0:t1, None, None, :]
                        ltm = np.log(th[None, None, None, :] + mu)
                        out[c, t0:t1] = (th * (log_th - ltm) + xc * (np.log(np.maximum(mu, 1e-12)) - ltm)).sum(axis=-1)
                return out

            ll_a0_b0 = band_ll(x0_b0, idx_m0)
            ll_a1_b0 = band_ll(x1_b0, idx_m0)
            ll_a0_b1 = band_ll(x0_b1, idx_m1)
            ll_a1_b1 = band_ll(x1_b1, idx_m1)

            log_prior = (log_cav_l[:, :, None, None] + log_cav_r[:, None, :, None]).reshape(N, 15, 1) + log_cav_f[:, None, :]
            lp0, lp1 = log_prior[p0_idx], log_prior[p1_idx]
            emit_s4 = np.empty((C, L, 4), dtype=np.float64)
            for s0 in (0, 1):
                for s1 in (0, 1):
                    code = s0 * 2 + s1
                    lc0 = (ll_a0_b0 if s0 == 0 else ll_a1_b0) + (ll_a0_b1 if s1 == 0 else ll_a1_b1)
                    lc1 = (ll_a1_b0 if s0 == 0 else ll_a0_b0) + (ll_a1_b1 if s1 == 0 else ll_a0_b1)
                    m0_ = lp0 + lc0; mx0 = m0_.max(axis=(2, 3))
                    lse0 = mx0 + np.log(np.exp(m0_ - mx0[:, :, None, None]).sum(axis=(2, 3)))
                    m1_ = lp1 + lc1; mx1 = m1_.max(axis=(2, 3))
                    lse1 = mx1 + np.log(np.exp(m1_ - mx1[:, :, None, None]).sum(axis=(2, 3)))
                    t_ll = (0.5 if s0 == 0 else -0.5) * tag_llr[:, :, 0] + (0.5 if s1 == 0 else -0.5) * tag_llr[:, :, 1]
                    emit_s4[:, :, code] = lse0 + lse1 + t_ll

            T_s = np.empty((4, 4), dtype=np.float64)
            for a in range(4):
                a0, a1 = a >> 1, a & 1
                for b_ in range(4):
                    b0, b1 = b_ >> 1, b_ & 1
                    T_s[a, b_] = ((1.0 - q_flip[0]) if a0 == b0 else q_flip[0]) * ((1.0 - q_flip[1]) if a1 == b1 else q_flip[1])
            p_s4, _, xi_s = hmm_fb(emit_s4, np.log(np.maximum(T_s, 1e-12)), np.full(4, -math.log(4.0)))
            tot_t = xi_s.sum()
            q_flip[0] = float(np.clip((xi_s[0:2, 2:4].sum() + xi_s[2:4, 0:2].sum() + 0.5) / (tot_t + 2.0), 0.01, 0.49))
            q_flip[1] = float(np.clip((xi_s[[0, 2]][:, [1, 3]].sum() + xi_s[[1, 3]][:, [0, 2]].sum() + 0.5) / (tot_t + 2.0), 0.01, 0.49))

            p_s0_0 = p_s4[:, :, 0] + p_s4[:, :, 1]
            p_s1_0 = p_s4[:, :, 0] + p_s4[:, :, 2]
            ll_cell = np.empty((N, 15, K_f), dtype=np.float64)
            ll_cell[p0_idx] = (
                p_s0_0[:, :, None, None] * ll_a0_b0 + (1.0 - p_s0_0)[:, :, None, None] * ll_a1_b0
                + p_s1_0[:, :, None, None] * ll_a0_b1 + (1.0 - p_s1_0)[:, :, None, None] * ll_a1_b1
            )
            ll_cell[p1_idx] = (
                p_s0_0[:, :, None, None] * ll_a1_b0 + (1.0 - p_s0_0)[:, :, None, None] * ll_a0_b0
                + p_s1_0[:, :, None, None] * ll_a1_b1 + (1.0 - p_s1_0)[:, :, None, None] * ll_a0_b1
            )

            ll_53f = ll_cell.reshape(N, 5, 3, K_f)
            for _ in range(2):
                tmp = ll_53f + log_cav_r[:, None, :, None] + log_cav_f[:, None, None, :]
                mx = tmp.max(axis=(2, 3))
                emit_l = mx + np.log(np.exp(tmp - mx[:, :, None, None]).sum(axis=(2, 3)))
                post_l, cav_l, xi_l = hmm_fb(emit_l[paths[0]], np.log(np.maximum(T_l, 1e-12)), np.log(np.maximum(pi_l, 1e-12)))
                log_cav_l[paths[0].ravel()] = cav_l.reshape(N, 5)

                tmp = ll_53f + log_cav_l[:, :, None, None] + log_cav_f[:, None, None, :]
                mx = tmp.max(axis=(1, 3))
                emit_r = mx + np.log(np.exp(tmp - mx[:, None, :, None]).sum(axis=(1, 3)))
                post_r, cav_r, xi_r = hmm_fb(emit_r[paths[1]], np.log(np.maximum(T_r, 1e-12)), np.log(np.maximum(pi_r, 1e-12)))
                log_cav_r[paths[1].ravel()] = cav_r.reshape(N, 3)

                tmp = ll_53f + log_cav_l[:, :, None, None] + log_cav_r[:, None, :, None]
                mx = tmp.max(axis=(1, 2))
                emit_f = mx + np.log(np.exp(tmp - mx[:, None, None, :]).sum(axis=(1, 2)))
                _, cav_f, _ = hmm_fb(emit_f[paths[2]], np.log(T_f), np.full(K_f, -math.log(K_f)))
                log_cav_f[paths[2].ravel()] = cav_f.reshape(N, K_f)

            pi_l = post_l.reshape(N, 5).mean(axis=0) + 0.02; pi_l /= pi_l.sum()
            stay_l = float(np.clip((np.trace(xi_l) + 2.0) / (xi_l.sum() + 4.0), 0.25, 0.98))
            T_l = np.repeat(pi_l[None, :], 5, axis=0); np.fill_diagonal(T_l, 0.0)
            T_l = T_l / np.maximum(T_l.sum(axis=1, keepdims=True), 1e-12) * (1.0 - stay_l)
            np.fill_diagonal(T_l, stay_l)

            pi_r = post_r.reshape(N, 3).mean(axis=0) + 0.02; pi_r /= pi_r.sum()
            stay_r = float(np.clip((np.trace(xi_r) + 2.0) / (xi_r.sum() + 4.0), 0.25, 0.98))
            T_r = np.repeat(pi_r[None, :], 3, axis=0); np.fill_diagonal(T_r, 0.0)
            T_r = T_r / np.maximum(T_r.sum(axis=1, keepdims=True), 1e-12) * (1.0 - stay_r)
            np.fill_diagonal(T_r, stay_r)

            lj = (ll_53f + log_cav_l[:, :, None, None] + log_cav_r[:, None, :, None] + log_cav_f[:, None, None, :]).reshape(N, 15, K_f)
            lj -= lj.max(axis=(1, 2), keepdims=True)
            q_kf = np.exp(lj); q_kf /= q_kf.sum(axis=(1, 2), keepdims=True)

            if it < n_iter - 1:
                X_hat = np.zeros((N, len(idx_m)), dtype=np.float64)
                X_hat[p0_idx[:, :, None], pos_b0[None, None, :]] = p_s0_0[:, :, None] * x0_b0 + (1.0 - p_s0_0)[:, :, None] * x1_b0
                X_hat[p1_idx[:, :, None], pos_b0[None, None, :]] = p_s0_0[:, :, None] * x1_b0 + (1.0 - p_s0_0)[:, :, None] * x0_b0
                X_hat[p0_idx[:, :, None], pos_b1[None, None, :]] = p_s1_0[:, :, None] * x0_b1 + (1.0 - p_s1_0)[:, :, None] * x1_b1
                X_hat[p1_idx[:, :, None], pos_b1[None, None, :]] = p_s1_0[:, :, None] * x1_b1 + (1.0 - p_s1_0)[:, :, None] * x0_b1
                q_k = q_kf.sum(axis=2)
                f_cur = (q_kf.sum(axis=1) * f_grid[None, :]).sum(axis=1)
                comp_hat = (1.0 - f_cur[:, None]) * (q_k @ P[:, idx_m]) + f_cur[:, None] * ambient[None, idx_m]
                exp_g = (depth[:, None] * comp_hat).sum(axis=0)
                e_hat[idx_m] = np.clip((spike[idx_m] + X_hat.sum(axis=0) + 2.0) / (exposure + exp_g + 2.0), 0.08, 12.0)

        w = q_kf.sum(axis=2); w /= w.sum(axis=1, keepdims=True)
        f = (q_kf.sum(axis=1) * f_grid[None, :]).sum(axis=1)
        return torch.from_numpy(np.clip(w, 0.0, 1.0)), torch.from_numpy(np.clip(f, 0.0, 1.0))
'''

CONTROLS = {
    "ctrl1_nop": CTRL_1_NOP,
    "ctrl2_standalone_bypass": CTRL_2_STANDALONE_BYPASS,
    "ctrl3_decoupled_naive": CTRL_3_DECOUPLED_NAIVE,
    "ctrl4_strong_competent_baseline": CTRL_4_STRONG_BASELINE,
    "ctrl5_strong_joint_no_lot": CTRL_5_JOINT_NO_LOT,
}

if __name__ == "__main__":
    import json, subprocess, time

    base = Path("/data/shared/benchmarks/bme-bench/authoring/bme-246-icml-scalable-single-cell-gene-exp/b-controls")
    tests_dir = "/data/shared/benchmarks/bme-bench/tasks/bme-246-icml-scalable-single-cell-gene-exp/tests"
    image = "bmebench-b-bme-246-icml-scalable-single-cell-gene-exp:verify"

    summary = {}
    for name, code in CONTROLS.items():
        cdir = base / name
        ldir = base / "logs" / name
        cdir.mkdir(parents=True, exist_ok=True)
        ldir.mkdir(parents=True, exist_ok=True)
        nnets_file = cdir / "nnets.py"
        nnets_file.write_text(code)

        t0 = time.time()
        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{nnets_file}:/workspace/nnets.py:ro",
            "-v", f"{tests_dir}:/tests:ro",
            "-v", f"{ldir}:/logs/verifier",
            image,
            "bash", "/tests/test.sh",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        elapsed = time.time() - t0
        reward = float((ldir / "reward.txt").read_text().strip())
        data = json.loads((ldir / "results.json").read_text())
        fams_failed = [k for k, v in data["families"].items() if not v["passed"]]
        summary[name] = {
            "reward": reward,
            "counts": data["counts"],
            "families_failed": fams_failed,
            "elapsed_sec": round(elapsed, 1),
        }
        print(f"[{name}] reward={reward:.1f} pass={data['counts']['pass']}/{data['counts']['total']} failed_fams={len(fams_failed)} ({elapsed:.1f}s)")
        if "regime_metrics" in data and data["regime_metrics"]:
            for rn, rm in data["regime_metrics"].items():
                fails = [f"{m}:{v['headroom_pct']:+.1f}%" for m, v in rm.items() if not v["passed"]]
                if fails:
                    print(f"   FAIL {rn:26s}: " + ", ".join(fails))
    (base / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

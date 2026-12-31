import torch
import torch.nn as nn
from layers import CrossAttentionBlock


class Decoder(nn.Module):
    def __init__(
        self,
        n_genes: int,
        n_embed: int,
        n_embed_latent: int,
        n_head: int,
        n_head_cross: int,
        n_layer: int,
        n_inducing_points: int,
        dropout: float,
        bias: bool,
        multiple_of: int,
        layernorm_eps: float,
        norm_layer: str,
        shared_embedding: bool,
        use_adaln: bool = False,
    ):
        super().__init__()

        self.gene_embedding = (
            nn.Embedding(n_genes + 1, n_embed) if not shared_embedding else nn.Identity()
        )
        self.decoder_layers = nn.ModuleList([])

        self.decoder_latent_input = nn.Sequential(
            nn.LayerNorm(n_embed_latent, eps=layernorm_eps, elementwise_affine=False),
            nn.Linear(n_embed_latent, n_embed, bias=bias),
        )

        if n_layer != 0:
            raise ValueError("This checkpoint uses only the terminal cross-attention block")
        self.decoder_cross_attention = CrossAttentionBlock(
            n_embed=n_embed,
            n_inducing_points=0,
            n_head=n_head_cross,
            dropout=dropout,
            bias=bias,
            norm_layer=norm_layer,
            multiple_of=multiple_of,
            layernorm_eps=layernorm_eps,
            use_adaln=use_adaln,
        )

    def forward(
        self,
        x: torch.Tensor,
        genes: torch.Tensor,
        condition: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        x = self.decoder_latent_input(x)
        for layer in self.decoder_layers:
            x = layer(x, condition)
        q = self.gene_embedding(genes)
        output = self.decoder_cross_attention(x, q, condition)
        return output

    def reconstruct(self, head, latent, genes, assay):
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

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
        # Control 3: decoupled / naive solver using real profiles, raw spike/exposure,
        # greedy raw tag decoding (assuming v=0), no buffer/lot/track coupling.
        import panel
        from counts import log_nb_positive

        with torch.no_grad():
            P, theta_mat = panel.profiles(self, head, latent, genes)
            theta = theta_mat[0]
            counts = assay["counts"]
            depth = assay["depth"]
            ambient = assay["ambient"]
            spike = assay["spike"].to(torch.float64)
            exposure = float(assay["exposure"])
            pairs = assay["pairs"]
            band = assay["band"]
            tags = assay["tags"]

            N, G = counts.shape
            C, L, _ = pairs.shape
            H = L // 2
            meas = counts[0] >= 0
            e_hat = (spike + 0.5) / (exposure + 0.5)
            e_hat = e_hat.clamp(min=0.05, max=20.0)

            # Greedy raw tag decoding assuming v=0
            tags_h = tags.view(C, H, 2, 2, 2)  # [C, H, k, b, y]
            bit0 = (tags_h[:, :, 0, :, 1] > tags_h[:, :, 0, :, 0]).to(torch.int64)
            bit1 = (tags_h[:, :, 1, :, 1] > tags_h[:, :, 1, :, 0]).to(torch.int64)
            s_hat = bit0 + 2 * bit1  # [C, H, 2]

            # Unroute counts using s_hat
            X_hat = counts.clone()
            meas_b0 = meas & (band == 0)
            meas_b1 = meas & (band == 1)
            idx4 = torch.arange(4, dtype=torch.int64)
            for c in range(C):
                for h in range(H):
                    ids = pairs[c, 2 * h : 2 * h + 2, :].reshape(4)
                    s0 = int(s_hat[c, h, 0].item())
                    s1 = int(s_hat[c, h, 1].item())
                    X_hat[ids.unsqueeze(1), torch.where(meas_b0)[0].unsqueeze(0)] = counts[
                        ids[idx4 ^ s0].unsqueeze(1), torch.where(meas_b0)[0].unsqueeze(0)
                    ]
                    X_hat[ids.unsqueeze(1), torch.where(meas_b1)[0].unsqueeze(0)] = counts[
                        ids[idx4 ^ s1].unsqueeze(1), torch.where(meas_b1)[0].unsqueeze(0)
                    ]

            Xm = X_hat[:, meas].to(torch.float64)
            Pm = P[:, meas]
            am = ambient[meas]
            thm = theta[meas]
            em = e_hat[meas]

            f_grid = torch.linspace(0.05, 0.85, 9, dtype=torch.float64)
            ll = torch.empty((N, 15, len(f_grid)), dtype=torch.float64)
            for fi, fv in enumerate(f_grid):
                comp = (1.0 - fv) * Pm + fv * am.unsqueeze(0)  # [15, Gm]
                mu = depth[:, None, None] * (em[None, :] * comp)[None, :, :]
                ll[:, :, fi] = log_nb_positive(Xm[:, None, :], mu, thm[None, None, :]).sum(dim=-1)

            m = ll.amax(dim=(1, 2), keepdim=True)
            p_kf = torch.exp(ll - m)
            p_kf = p_kf / p_kf.sum(dim=(1, 2), keepdim=True).clamp(min=1e-300)
            w = p_kf.sum(dim=2)
            w = w / w.sum(dim=1, keepdim=True)
            f = (p_kf.sum(dim=1) * f_grid[None, :]).sum(dim=1).clamp(0.0, 1.0)
            return w, f

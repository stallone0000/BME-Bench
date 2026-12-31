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

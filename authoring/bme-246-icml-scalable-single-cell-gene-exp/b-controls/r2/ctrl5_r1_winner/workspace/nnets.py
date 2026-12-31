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
        """Return state probabilities and ambient fractions in input cell order."""
        from panel import profiles
        from reconstruction import reconstruct

        order = genes.argsort()
        profile, theta = profiles(self, head, latent, genes[order])
        weights, fraction = reconstruct(
            profile.detach().numpy(), theta[0].detach().numpy(), assay, order.numpy()
        )
        return torch.from_numpy(weights), torch.from_numpy(fraction)

# Modified excerpt under Apache-2.0. Standalone imports and compact documentation.
import torch
import torch.nn as nn
import logging
logger = logging.getLogger(__name__)


class ResidualMLP(nn.Module):

    def __init__(self, dim, hidden):
        super().__init__()
        self.lin1 = nn.Linear(dim, hidden)
        self.lin2 = nn.Linear(hidden, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        h = torch.nn.functional.gelu(self.lin1(x))
        h = self.lin2(h)
        return self.norm(x + h)


class ValueNetwork(nn.Module):

    def __init__(self, index_embed_dim: int, value_mlp_dim: int, scalar_modulation: bool = False):
        super().__init__()
        value_mlp_out_dim = 2 if scalar_modulation else (2 * index_embed_dim)
        self.lin1 = nn.Linear(1 + index_embed_dim, value_mlp_dim)
        self.lin2 = nn.Linear(value_mlp_dim, value_mlp_out_dim)

    def forward(self, x):
        h = torch.nn.functional.gelu(self.lin1(x))
        h = self.lin2(h)
        return h


class SparseMetadataEncoder(nn.Module):

    def __init__(
        self,
        num_features: int,
        index_embed_dim: int = 64,
        value_mlp_dim: int = 32,
        out_dim: int = 128,
        aggregation: str = "mean",
        learnable_norm: bool = False,
        p_post_dropout: float = 0.05,
        reduce: bool = True,
        scalar_modulation: bool = False,
        learn_missing_emb: bool = False,
    ):
        super().__init__()
        self.out_dim = out_dim
        self.scalar_modulation = scalar_modulation
        self.index_emb = nn.Embedding(num_features, index_embed_dim)
        if learn_missing_emb:
            logger.info("Using learnable missing embedding")
            self.missing_emb = nn.Parameter(torch.randn(index_embed_dim))
        else:
            self.register_buffer("missing_emb", torch.zeros(index_embed_dim), persistent=False)
        self.learn_missing_emb = learn_missing_emb
        if not scalar_modulation:
            value_mlp_out_dim = index_embed_dim * 2
            self.value_mlp = nn.Sequential(
                nn.Linear(1 + index_embed_dim, value_mlp_dim),
                nn.GELU(),
                nn.Linear(value_mlp_dim, value_mlp_out_dim),
            )
        else:
            self.value_mlp = ValueNetwork(
                index_embed_dim=index_embed_dim, value_mlp_dim=value_mlp_dim, scalar_modulation=scalar_modulation
            )
        self.post = nn.Sequential(
            ResidualMLP(index_embed_dim, index_embed_dim * 2),
            nn.Dropout(p_post_dropout),
            nn.Linear(index_embed_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )
        assert aggregation in ("sum", "mean"), "aggregation must be 'sum' or 'mean'"
        self.aggregation = aggregation
        self.learnable_norm = learnable_norm
        if self.learnable_norm:
            self.value_scale = nn.Parameter(torch.ones(num_features))
            self.value_shift = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("value_scale", None)
            self.register_parameter("value_shift", None)
        self.reduce = reduce

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        B, S, F = x.shape
        x_flat = x.view(B * S, F)
        mask = ~torch.isnan(x_flat)
        idxs = torch.nonzero(mask, as_tuple=False)
        if idxs.numel() == 0:
            if not self.learn_missing_emb:
                if self.reduce:
                    return torch.zeros(B, self.out_dim, device=device, dtype=x.dtype)
                return torch.zeros(B, S, self.out_dim, device=device, dtype=x.dtype)
            else:
                mt = self.missing_emb.to(dtype=x.dtype)
                agg_full = mt.unsqueeze(0).expand(B * S, -1).contiguous()
                out_flat = self.post(agg_full)
                out = out_flat.view(B, S, -1)
                if self.reduce:
                    return out.mean(dim=1)
                return out
        sample_idx = idxs[:, 0]
        feat_idx = idxs[:, 1]
        vals = x_flat[sample_idx, feat_idx].unsqueeze(1)
        if logger.isEnabledFor(logging.DEBUG):
            has_nan = torch.isnan(vals).any()
            has_inf = torch.isinf(vals).any()
            if has_nan or has_inf:
                logger.debug(
                    "[SparseEncoder] vals has NaN=%s Inf=%s  (N=%d observed tokens)",
                    has_nan.item(),
                    has_inf.item(),
                    vals.shape[0],
                )
        if self.learnable_norm:
            norm_sc = self.value_scale[feat_idx].unsqueeze(1)
            norm_shift = self.value_shift[feat_idx].unsqueeze(1)
            vals = vals * norm_sc + norm_shift
        idx_emb = self.index_emb(feat_idx)
        val_input = torch.cat([vals, idx_emb], dim=1)
        val_params = self.value_mlp(val_input)
        alpha, beta = val_params.chunk(2, dim=1)
        modulated_feat = idx_emb * (1 + alpha) + beta
        agg_dim = idx_emb.shape[1]
        agg = torch.zeros(B * S, agg_dim, device=device, dtype=modulated_feat.dtype)
        agg = agg.index_add(0, sample_idx, modulated_feat)
        if self.aggregation == "mean":
            counts = mask.sum(dim=1).clamp(min=1).to(agg.dtype).unsqueeze(1)
            agg = agg / counts
        per_sample_obs = mask.sum(dim=1)
        all_nan_mask = per_sample_obs == 0
        if all_nan_mask.any():
            agg = agg.clone()
            agg[all_nan_mask] = self.missing_emb.to(agg.dtype)
        out_flat = self.post(agg)
        out = out_flat.view(B, S, -1)
        if self.reduce:
            out = out.mean(dim=1)
        return out

    # Extension boundary
    def evidence(self, pixels, tags, frame_logits):
        """Return header trust and optional in-memory context for assembly."""
        raise NotImplementedError

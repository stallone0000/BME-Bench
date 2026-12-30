import math
from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


class ExpertRouter(nn.Module):
    """Router for expert-choice of embeddings"""

    def __init__(self, num_exp, n_emb, capacity_factor):
        super().__init__()
        self.router = nn.Linear(n_emb, num_exp, bias=False)
        nn.init.uniform_(self.router.weight, -1e-4, 1e-4)  # Tiny initial weights

        self.capacity_factor = capacity_factor
        self.num_exp = num_exp

    def subject_maps(self, scan, tuning):
        import numpy as np
        pts = np.linspace(-3.5, 3.5, 8, dtype=np.float64)
        xx, yy = np.meshgrid(pts, pts)
        gx, gy = xx.ravel(), yy.ravel()
        xy, sigma, gaze = scan['xy'], scan['sigma'], scan['gaze']
        cx = xy[None, :, 0] + gaze[:, None, 0]
        cy = xy[None, :, 1] + gaze[:, None, 1]
        dx = gx[None, None, :] - cx[:, :, None]
        dy = gy[None, None, :] - cy[:, :, None]
        raw = np.exp(-(dx * dx + dy * dy) / (2.0 * (sigma[None, :, None] ** 2)))
        u = raw / raw.sum(axis=-1, keepdims=True)
        M = np.empty((u.shape[0], u.shape[1], 128), dtype=np.float64)
        M[:, :, :64] = u * tuning[None, :, 0:1]
        M[:, :, 64:] = u * tuning[None, :, 1:2]
        return np.ascontiguousarray(M, dtype=np.float64)

    def forward(self, x):
        # B D L
        x = x.transpose(-1, -2)
        B, D, H = x.size()
        router_logit = self.router(x)
        router_logit = F.softmax(router_logit, dim=-1)

        top_k = int(D / self.num_exp * self.capacity_factor)
        order = torch.argsort(router_logit, dim=1, descending=True, stable=True)
        topk_indices = order[:, :top_k]
        weights = router_logit.gather(1, topk_indices)
        _, k, E = topk_indices.shape

        expanded_tokens = x.unsqueeze(2).expand(B, D, E, H)  # [B, D, E, H]
        expanded_indices = topk_indices.unsqueeze(-1).expand(B, k, E, H)  # [B, k, E, H]
        selected_tokens = torch.gather(expanded_tokens, dim=1, index=expanded_indices)  # [B, k, E, H]
        # (E B H k), (E B k), (E, B, k)
        return selected_tokens.permute(2, 0, 3, 1), weights.permute(2, 0, 1), topk_indices.permute(2, 0, 1)


class DiffuseSpaceRouterCrossAttn(nn.Module):
    """Cross-attention router that manually implements the attention mechanism."""
    def __init__(self, n_emb, temp=1, dropout=0.0, scale_output=False, learn_query=False, **kwargs):
        super().__init__()
        self.embedding_dim = n_emb
        self.scale_output = scale_output
        self.temp = temp
        self.q_proj = nn.Linear(32, n_emb, bias=False)

        # Add key and value projections
        self.k_proj = nn.Linear(n_emb, n_emb, bias=False)
        self.v_proj = nn.Linear(n_emb, n_emb, bias=False)

        if learn_query:
            self.query = nn.Parameter(torch.randn(1, 1, 32))

        self.dropout = nn.Dropout(dropout)

        # Scaling factor for attention scores
        self.scale = 1.0 / math.sqrt(n_emb)

    def forward(self, experts_embedding, query=None, need_weights=False):
        E, B, L_key, D = experts_embedding.shape

        if query is None: query = self.query.repeat(B, 1, 1)  # (B, L_query, D)

        query = self.q_proj(query.flatten(2)).mean(1, keepdim=True)  # (B, L_query, D)
        Bq, L_query, Dq = query.shape

        if B != Bq or D != Dq:
            raise ValueError(f"Batch or dimension mismatch: query({Bq},{Dq}) vs experts({B},{D})")

        kv = experts_embedding.permute(1, 0, 2, 3).reshape(B, E * L_key, D)

        keys = self.k_proj(kv)      # (B, E*L_key, D)
        values = self.v_proj(kv)    # (B, E*L_key, D)

        # (B, L_query, D) x (B, D, E*L_key) -> (B, L_query, E*L_key)
        attn_scores = torch.bmm(query, keys.transpose(1, 2)) * self.scale
        attn_weights = F.softmax(attn_scores / self.temp, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # (B, L_query, E*L_key) x (B, E*L_key, D) -> (B, L_query, D)
        attn_output = torch.bmm(attn_weights, values) + experts_embedding.mean(0)

        return attn_output, attn_weights


class DiffuseTimeRouterAttn(nn.Module):
    """
    Time Router that uses single-head attention with temperature scaling to dynamically
    select granularity levels based on diffusion timestep and optional context.
    """

    def __init__(
        self,
        num_granularity_levels: int = 3,  # e.g., coarse, medium, fine
        hidden_dim: int = 768,
        embedding_dim: int = 4,
        dropout: float = 0.,
        context_dim: int = 784,
        use_context: bool = False,
        context_as_key: bool = False,
        temperature: float = 1.5,  # Temperature parameter for attention scaling
        **kwargs
    ):
        super().__init__()

        self.num_granularity_levels = num_granularity_levels
        self.hidden_dim = hidden_dim
        self.context_as_key = context_as_key
        self.temperature = temperature
        self.dropout = nn.Dropout(dropout)

        if self.context_as_key:
            assert context_dim is not None, "Context dimension must be provided for using context as key"

        # Learnable granularity level embeddings
        self.granularity_embeddings = nn.Parameter(
            torch.randn(num_granularity_levels, hidden_dim)
        )
        self.timestep_proj = nn.Linear(embedding_dim, hidden_dim)

    def forward(
        self,
        t_emb: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        time_step: float = None,
        multiply_prior: bool = False,
        **kwargs
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        batch_size = t_emb.shape[0]

        # 1. Embed the timestep
        query = self.timestep_proj(t_emb)  # [batch_size, hidden_dim]
        key_value = self.granularity_embeddings.unsqueeze(0).repeat(batch_size, 1, 1)
        query = query.unsqueeze(1)  # [batch_size, 1, hidden_dim]

        attn_scores = torch.bmm(query, key_value.transpose(1, 2))  # [batch_size, 1, num_granularity_levels]
        attn_scores = attn_scores / (math.sqrt(self.hidden_dim) * self.temperature)
        attn_weights = F.softmax(attn_scores, dim=-1)  # [batch_size, 1, num_granularity_levels]
        attn_weights = self.dropout(attn_weights)

        attn_weights = attn_weights.squeeze(1)  # [batch_size, num_granularity_levels]
        selection_result = torch.argmax(attn_weights, dim=-1)  # [batch_size]

        return attn_weights, selection_result

class DiffuseRouter(nn.Module):
    def __init__(
        self,
        time_router_class,
        space_router_class,
        num_granularity_levels: int = 3,
        num_experts_per_granularity: List[int] = [4, 8, 16],  # Each granularity can have different number of experts
        embedding_dim: int = 1280,
        time_router_hidden_dim: int = 768,
        soft_time_routing: bool = True,
        time_router_kwargs: dict = {},
        space_router_kwargs: dict = {},
        time_embedder: Optional[nn.Module] = None,
        enable_time=True,
        enable_space=False,
    ):
        super().__init__()
        self.num_granularity_levels = num_granularity_levels
        self.num_experts_per_granularity = num_experts_per_granularity
        self.embedding_dim = embedding_dim
        self.soft_time_routing = soft_time_routing
        self.enable_time = enable_time
        self.enable_space = enable_space

        if enable_time:
            self.time_router = time_router_class(
                num_granularity_levels=num_granularity_levels,
                embedding_dim=4,  # Dimension for timestep embedding
                hidden_dim=time_router_hidden_dim,
                temperature=1,
                **time_router_kwargs
            )

        if enable_space:
            self.space_routers = nn.ModuleList()
            for num_experts in num_experts_per_granularity:
                # Each space router will handle attention-based routing between experts # at a specific granularity level
                self.space_routers.append(space_router_class(
                    num_exp=num_experts,
                    n_emb=embedding_dim,
                    seq_len=1,
                    **space_router_kwargs
                ))

    def forward(
        self,
        time_emb: torch.Tensor,
        expert_embeddings: List[torch.Tensor],
        time_step: int,
        total_steps: int,
        context_embedding: Optional[torch.Tensor] = None,
        training: bool = True,
    ) -> torch.Tensor:
        granularity_probs, _ = self.time_router(time_emb, training=training, context=context_embedding, time_step=time_step)
        batch_size = expert_embeddings[0].shape[-3]
        L, D = expert_embeddings[0].shape[-2:]

        final_embeddings = expert_embeddings[0].new_zeros(batch_size, L, D)
        # Apply each space router to its corresponding granularity level
        for gran_idx in range(self.num_granularity_levels):
            assert gran_idx < len(expert_embeddings), "Granularity index exceeds number of expert embeddings"
            routed_embeddings, _ = self.space_routers[gran_idx](expert_embeddings[gran_idx], query=context_embedding)
            # Weight by granularity probabilities and add to final result
            final_embeddings += routed_embeddings * granularity_probs[:, gran_idx].view(batch_size, 1, 1)
        return final_embeddings

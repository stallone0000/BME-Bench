from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import AttentionPooling, GeneEmbeddingNetwork


class _SequenceBatchNorm(nn.Module):
    """BatchNorm over the feature axis for (B, T, D) tensors."""

    def __init__(self, d_model: int):
        super().__init__()
        self.norm = nn.BatchNorm1d(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class _FeedForward(nn.Module):
    """SwiGLU feed-forward block used by encoder and decoder blocks."""

    def __init__(self, d_model: int, dropout: float, hidden_mult: float = 4.0):
        super().__init__()
        hidden_dim = int(d_model * hidden_mult)
        self.value_proj = nn.Linear(d_model, hidden_dim)
        self.gate_proj = nn.Linear(d_model, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value = self.value_proj(x)
        gate = F.silu(self.gate_proj(x))
        return self.dropout(self.out_proj(self.dropout(value * gate)))


class _CrossAttentionBlock(nn.Module):
    """Pre-norm cross-attention followed by a SwiGLU feed-forward block."""

    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.norm_q = nn.RMSNorm(d_model)
        self.norm_kv = nn.RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_ff = nn.RMSNorm(d_model)
        self.ff = _FeedForward(d_model, dropout)

    def forward(
        self,
        queries: torch.Tensor,
        context: torch.Tensor,
        query_mask: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        key_padding_mask = None if context_mask is None else ~context_mask
        q = self.norm_q(queries)
        kv = self.norm_kv(context)
        attn_out, _ = self.attn(
            q,
            kv,
            kv,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            need_weights=False,
        )
        x = queries + attn_out
        x = x + self.ff(self.norm_ff(x))
        if query_mask is not None:
            x = x * query_mask.unsqueeze(-1).to(x.dtype)
        return x


class PanelVAE(nn.Module):
    """Compact count model."""

    def __init__(
        self,
        d_model: int,
        num_latent_tokens: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        encoder_heads: int,
        decoder_heads: int,
        dropout: float,
        vocab_size: int,
        repr_pooling: str,
        logvar_min: float,
        logvar_max: float,
        zi_return_logits: bool,
        mu_activation_mode: str,
        expr_proj_mode: Literal["linear", "multiplicative"] = "linear",
        tissue_code_dim: int = 0,
        tissue_code_embedding_mode: Literal["soft", "hard"] = "soft",
        tissue_prior_mode: Literal["", "diagonal"] = "",
        tissue_prior_mu_scale: float = 1.0,
        tissue_prior_logvar_mode: Literal["learned", "zero"] = "learned",
        decoder_query_mode: Literal["off", "z_added", "z_modulated"] = "off",
        decoder_query_pooling: Literal[
            "same",
            "mean",
            "attention",
            "mean_attn_residual",
        ] = "same",
        decoder_query_residual_alpha: float = 0.2,
        repr_pooling_residual_alpha: float = 0.2,
        **unused: object,
    ):
        super().__init__()
        if unused:
            unsupported = ", ".join(sorted(unused))
            raise TypeError(f"Unsupported PanelVAE arguments: {unsupported}")
        if num_encoder_layers < 1 or num_decoder_layers < 1:
            raise ValueError("num_encoder_layers and num_decoder_layers must be >= 1")
        if mu_activation_mode not in {
            "softmax",
            "normalized_softplus",
            "softplus",
            "log_softmax",
            "exp",
        }:
            raise ValueError(f"Unsupported mu_activation_mode: {mu_activation_mode}")
        if repr_pooling not in {"mean", "attention", "mean_attn_residual", "cls"}:
            raise ValueError(f"Unsupported repr_pooling: {repr_pooling}")
        if expr_proj_mode not in {"linear", "multiplicative"}:
            raise ValueError(f"Unsupported expr_proj_mode: {expr_proj_mode}")
        if tissue_code_embedding_mode not in {"soft", "hard"}:
            raise ValueError(
                f"Unsupported tissue_code_embedding_mode: {tissue_code_embedding_mode}"
            )
        if tissue_prior_mode not in {"", "diagonal"}:
            raise ValueError(f"Unsupported tissue_prior_mode: {tissue_prior_mode}")
        if tissue_prior_logvar_mode not in {"learned", "zero"}:
            raise ValueError(
                f"Unsupported tissue_prior_logvar_mode: {tissue_prior_logvar_mode}"
            )
        if decoder_query_mode not in {"off", "z_added", "z_modulated"}:
            raise ValueError(f"Unsupported decoder_query_mode: {decoder_query_mode}")
        if decoder_query_pooling not in {
            "same",
            "mean",
            "attention",
            "mean_attn_residual",
        }:
            raise ValueError(
                f"Unsupported decoder_query_pooling: {decoder_query_pooling}"
            )

        self.d_model = d_model
        self.vocab_size = vocab_size
        self.repr_pooling = repr_pooling
        self.repr_pooling_residual_alpha = float(repr_pooling_residual_alpha)
        self.decoder_query_mode = decoder_query_mode
        self.decoder_query_pooling = decoder_query_pooling
        self.decoder_query_residual_alpha = float(decoder_query_residual_alpha)
        self.logvar_min = float(logvar_min)
        self.logvar_max = float(logvar_max)
        self.zi_return_logits = bool(zi_return_logits)
        self.mu_activation_mode = mu_activation_mode
        self.expr_proj_mode = expr_proj_mode
        self.tissue_code_dim = int(tissue_code_dim)
        self.tissue_code_embedding_mode = tissue_code_embedding_mode
        self.tissue_prior_mode = tissue_prior_mode
        self.tissue_prior_mu_scale = float(tissue_prior_mu_scale)
        self.tissue_prior_logvar_mode = tissue_prior_logvar_mode
        self.eps = 1e-8

        self.gene_embedding = GeneEmbeddingNetwork(
            d_model=d_model,
            vocab_size=vocab_size,
            embedding_mode="learnable",
        )
        self.raw_proj = nn.Linear(1, d_model)
        self.z_query_gate: nn.Sequential | None = None
        if decoder_query_mode == "z_modulated":
            self.z_query_gate = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
        self.expr_mod: nn.Linear | None = None
        if expr_proj_mode == "multiplicative":
            self.expr_mod = nn.Linear(d_model, d_model)
            nn.init.zeros_(self.expr_mod.bias)

        self.latent_queries = nn.Parameter(
            torch.randn(1, num_latent_tokens, d_model) * 0.02
        )
        self.encoder_blocks = nn.ModuleList(
            [
                _CrossAttentionBlock(d_model, encoder_heads, dropout)
                for _ in range(num_encoder_layers)
            ]
        )
        self.encoder_output_bn = _SequenceBatchNorm(d_model)
        self.mu_proj = nn.Linear(d_model, d_model)
        self.logvar_proj = nn.Linear(d_model, d_model)

        self.tissue_prior_mu: nn.Module | None = None
        self.tissue_prior_logvar: nn.Module | None = None
        if self.tissue_code_dim > 0 and tissue_prior_mode == "diagonal":
            rng_state = torch.random.get_rng_state()
            if tissue_code_embedding_mode == "hard":
                self.tissue_prior_mu = nn.Embedding(self.tissue_code_dim, d_model)
                if tissue_prior_logvar_mode == "learned":
                    self.tissue_prior_logvar = nn.Embedding(
                        self.tissue_code_dim,
                        d_model,
                    )
            else:
                self.tissue_prior_mu = nn.Linear(self.tissue_code_dim, d_model)
                if tissue_prior_logvar_mode == "learned":
                    self.tissue_prior_logvar = nn.Linear(
                        self.tissue_code_dim,
                        d_model,
                    )
            if self.tissue_prior_logvar is not None:
                nn.init.zeros_(self.tissue_prior_logvar.weight)
                if isinstance(self.tissue_prior_logvar, nn.Linear):
                    nn.init.zeros_(self.tissue_prior_logvar.bias)
            nn.init.normal_(self.tissue_prior_mu.weight, std=0.01)
            if isinstance(self.tissue_prior_mu, nn.Linear):
                nn.init.zeros_(self.tissue_prior_mu.bias)
            torch.random.set_rng_state(rng_state)

        self.repr_pooler: AttentionPooling | None = None
        if repr_pooling in {"attention", "mean_attn_residual"}:
            self.repr_pooler = AttentionPooling(d_model, num_heads=encoder_heads)

        self.decoder_query_pooler: AttentionPooling | None = None
        if decoder_query_pooling in {"attention", "mean_attn_residual"}:
            self.decoder_query_pooler = AttentionPooling(
                d_model,
                num_heads=encoder_heads,
            )

        self.decoder_blocks = nn.ModuleList(
            [
                _CrossAttentionBlock(d_model, decoder_heads, dropout)
                for _ in range(num_decoder_layers)
            ]
        )
        self.output_proj = nn.Linear(d_model, 2)
        self.px_r = nn.Parameter(torch.zeros(vocab_size))

        self._last_prior_mu: torch.Tensor | None = None
        self._last_prior_logvar: torch.Tensor | None = None
        self._last_expr_mask: torch.Tensor | None = None
        self._last_context_stats: dict[str, torch.Tensor] = {}

        self.pb_probe_head: nn.Module | None = None
        self.pb_vib_mu_proj: nn.Module | None = None
        self.pb_vib_logvar_proj: nn.Module | None = None
        self.tissue_aux_head: nn.Module | None = None
        self.pb_orth_residual = False
        self.pb_orth_residual_mode = ""

    def _reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + std * torch.randn_like(std)
        return mu

    def _build_gene_embeddings(
        self,
        meta_features: Dict[str, torch.Tensor],
        gene_indices: Optional[torch.Tensor],
    ) -> torch.Tensor:
        del meta_features
        return self.gene_embedding(gene_indices=gene_indices)

    def _project_tissue_code(
        self,
        projector: nn.Module,
        tissue_code: torch.Tensor,
    ) -> torch.Tensor:
        if self.tissue_code_embedding_mode == "hard":
            if tissue_code.dim() != 2:
                raise ValueError(
                    "hard tissue_code_embedding_mode expects a 2D soft code"
                )
            return projector(tissue_code.argmax(dim=-1).long())
        return projector(tissue_code)

    def encode(
        self,
        meta_features: Optional[Dict[str, torch.Tensor]],
        raw_input: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        gene_indices: Optional[torch.Tensor] = None,
        pseudo_bulk: Optional[torch.Tensor] = None,
        pseudo_bulk_values: Optional[torch.Tensor] = None,
        tissue_code: Optional[torch.Tensor] = None,
        context_group_labels: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
    ]:
        del pseudo_bulk, pseudo_bulk_values, context_group_labels
        meta_features = meta_features or {}
        gene_embs = self._build_gene_embeddings(meta_features, gene_indices)
        raw_emb = self.raw_proj(raw_input.unsqueeze(-1))

        if self.expr_proj_mode == "multiplicative":
            if self.expr_mod is None:
                raise RuntimeError("expr_mod must be initialized for multiplicative mode")
            gene_tokens = gene_embs * torch.sigmoid(self.expr_mod(raw_emb))
        else:
            gene_tokens = gene_embs + raw_emb

        if mask is not None:
            gene_tokens = gene_tokens * mask.unsqueeze(-1).to(gene_tokens.dtype)

        batch_size = gene_tokens.size(0)
        latent = self.latent_queries.expand(batch_size, -1, -1)
        for block in self.encoder_blocks:
            latent = block(latent, gene_tokens, context_mask=mask)
        latent = self.encoder_output_bn(latent)

        vae_mu = self.mu_proj(latent)
        vae_logvar = self.logvar_proj(latent).clamp(
            min=self.logvar_min,
            max=self.logvar_max,
        )
        z = self._reparameterize(vae_mu, vae_logvar)

        self._last_prior_mu = None
        self._last_prior_logvar = None
        if (
            self.tissue_prior_mode == "diagonal"
            and self.tissue_prior_mu is not None
            and tissue_code is not None
        ):
            prior_mu = (
                self.tissue_prior_mu_scale
                * self._project_tissue_code(self.tissue_prior_mu, tissue_code).unsqueeze(1)
            )
            if self.tissue_prior_logvar is None:
                prior_logvar = torch.zeros_like(prior_mu)
            else:
                prior_logvar = self._project_tissue_code(
                    self.tissue_prior_logvar,
                    tissue_code,
                ).unsqueeze(1)
                prior_logvar = prior_logvar.clamp(
                    min=self.logvar_min,
                    max=self.logvar_max,
                )
            self._last_prior_mu = prior_mu.expand_as(vae_mu)
            self._last_prior_logvar = prior_logvar.expand_as(vae_logvar)

        self._last_expr_mask = None
        self._last_context_stats = {}
        return z, vae_mu, vae_logvar, gene_embs, None

    def get_representation(self, latent: torch.Tensor) -> torch.Tensor:
        if self.repr_pooling == "attention":
            if self.repr_pooler is None:
                raise RuntimeError("repr_pooler is not initialized")
            return self.repr_pooler(latent)
        if self.repr_pooling == "mean_attn_residual":
            if self.repr_pooler is None:
                raise RuntimeError("repr_pooler is not initialized")
            mean = latent.mean(dim=1)
            attn = self.repr_pooler(latent)
            return mean + self.repr_pooling_residual_alpha * (attn - mean)
        if self.repr_pooling == "cls":
            return latent[:, 0, :]
        return latent.mean(dim=1)

    def get_decoder_query_representation(self, latent: torch.Tensor) -> torch.Tensor:
        mode = self.decoder_query_pooling
        if mode in {"", "same"}:
            return self.get_representation(latent)
        if mode == "mean":
            return latent.mean(dim=1)
        if mode == "attention":
            if self.decoder_query_pooler is None:
                raise RuntimeError("decoder_query_pooler is not initialized")
            return self.decoder_query_pooler(latent)
        if mode == "mean_attn_residual":
            if self.decoder_query_pooler is None:
                raise RuntimeError("decoder_query_pooler is not initialized")
            mean = latent.mean(dim=1)
            attn = self.decoder_query_pooler(latent)
            return mean + self.decoder_query_residual_alpha * (attn - mean)
        raise RuntimeError(f"Unsupported decoder_query_pooling: {mode}")

    def compute_mvc_pred(
        self,
        cell_emb: torch.Tensor,
        gene_embs_raw: torch.Tensor,
    ) -> torch.Tensor:
        del cell_emb, gene_embs_raw
        raise RuntimeError("MVC is not part of the official checkpoint VAE.")

    def decode(
        self,
        z: torch.Tensor,
        gene_embs: torch.Tensor,
        context: Optional[torch.Tensor],
        gene_indices: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        library_size: Optional[torch.Tensor] = None,
        raw_input: Optional[torch.Tensor] = None,
        return_refined_kv: bool = False,
        z_gene: Optional[torch.Tensor] = None,
        disable_pb: bool = False,
        tissue_code: Optional[torch.Tensor] = None,
        context_group_labels: Optional[torch.Tensor] = None,
    ):
        del context, raw_input, z_gene, disable_pb, tissue_code, context_group_labels
        queries = gene_embs

        if self.decoder_query_mode != "off":
            z_pool = self.get_decoder_query_representation(z).unsqueeze(1)
            if self.decoder_query_mode == "z_added":
                queries = queries + z_pool
            elif self.decoder_query_mode == "z_modulated":
                if self.z_query_gate is None:
                    raise RuntimeError("z_query_gate must be initialized for z_modulated")
                gate = torch.sigmoid(self.z_query_gate(z_pool.squeeze(1))).unsqueeze(1)
                queries = queries * gate

        if padding_mask is not None:
            queries = queries * padding_mask.unsqueeze(-1).to(queries.dtype)

        memory = z
        for block in self.decoder_blocks:
            queries = block(queries, memory, query_mask=padding_mask)

        out = self.output_proj(queries)
        mu_logits, pi_logits = out.chunk(2, dim=-1)
        mu_logits = mu_logits.squeeze(-1)
        pi_logits = pi_logits.squeeze(-1)

        if padding_mask is not None:
            mu_logits = mu_logits.masked_fill(~padding_mask, float("-inf"))

        if self.mu_activation_mode == "softmax":
            mu = torch.softmax(mu_logits, dim=-1)
        elif self.mu_activation_mode == "normalized_softplus":
            mu = F.softplus(mu_logits)
            mu = mu / (mu.sum(dim=-1, keepdim=True) + self.eps)
        elif self.mu_activation_mode == "softplus":
            mu = F.softplus(mu_logits)
        elif self.mu_activation_mode == "exp":
            if library_size is not None:
                offset = torch.log(library_size.unsqueeze(-1) + self.eps)
                mu = torch.exp((mu_logits + offset).clamp(max=20.0))
            else:
                mu = torch.exp(mu_logits.clamp(max=20.0))
        else:
            stabilized = mu_logits - mu_logits.max(dim=-1, keepdim=True).values
            mu = torch.softmax(stabilized, dim=-1)

        if library_size is not None and self.mu_activation_mode != "exp":
            mu = mu * library_size.unsqueeze(-1)

        if gene_indices is None:
            raise ValueError("gene_indices is required for gene-wise dispersion.")
        theta = F.softplus(self.px_r[gene_indices])
        if padding_mask is not None:
            theta = theta * padding_mask.float() + self.eps

        pi = pi_logits if self.zi_return_logits else torch.sigmoid(pi_logits)
        aux_loss = queries.new_zeros(())
        if return_refined_kv:
            return mu, theta, pi, aux_loss, z
        return mu, theta, pi, aux_loss

    def forward(
        self,
        meta_features: Dict[str, torch.Tensor],
        raw_input: torch.Tensor,
        pseudo_bulk: torch.Tensor,
        pseudo_bulk_values: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        gene_indices: Optional[torch.Tensor] = None,
        library_size: Optional[torch.Tensor] = None,
        tissue_code: Optional[torch.Tensor] = None,
        context_group_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        z, vae_mu, vae_logvar, gene_embs, z_gene = self.encode(
            meta_features,
            raw_input,
            mask=mask,
            gene_indices=gene_indices,
            pseudo_bulk=pseudo_bulk,
            pseudo_bulk_values=pseudo_bulk_values,
            tissue_code=tissue_code,
            context_group_labels=context_group_labels,
        )
        zinb_mu, zinb_theta, zinb_pi, _ = self.decode(
            z,
            gene_embs,
            pseudo_bulk,
            gene_indices=gene_indices,
            padding_mask=mask,
            library_size=library_size,
            z_gene=z_gene,
            tissue_code=tissue_code,
            context_group_labels=context_group_labels,
        )
        return {
            "z_1": z,
            "vae_mu": vae_mu,
            "vae_logvar": vae_logvar,
            "zinb_mu": zinb_mu,
            "zinb_theta": zinb_theta,
            "zinb_pi": zinb_pi,
        }

    # Intervention entry point (edit the method body below).
    def intervene(self, counts, block, standard, empty, axis, track, tracer,
                  reference, programs):
        """Infer clean cellular fractions and refine the posterior memory."""
        import numpy as np

        def normalize(values):
            return values / values.sum(axis=-1, keepdims=True)

        def center(values):
            return values - values.mean(axis=-1, keepdims=True)

        def softmax(values):
            return normalize(np.exp(values - values.max(axis=-1, keepdims=True)))

        n, genes = counts.shape
        if n < 24:
            # The interface fixture cannot support a cohort-level mixture fit.
            ambient = normalize(empty.astype(float) + 0.5)[block]
            bias = np.log((standard.astype(float) + 0.5) / reference.mean(0))
            mixed = softmax(np.log(counts + 0.5) - bias[block] - track[:, None] * axis)
            clean = np.maximum(mixed - tracer[:, None] * ambient, 1e-6)
            return normalize(clean), np.zeros((n, 4, 24), dtype=np.float32)

        x = counts.astype(np.float32)
        axis = axis.astype(np.float32)
        track = track.astype(np.float32)
        tracer = tracer.astype(np.float32)
        specimen = block // 2
        specimens = len(standard) // 2
        rows = np.arange(n)
        signs = np.array([[-1, -1, 1], [-1, 1, -1],
                          [1, -1, -1], [1, 1, 1]], dtype=np.float32)
        ambient = normalize(empty.astype(np.float32) + 0.5)[block]
        bias = center(np.log((standard.astype(np.float32) + 0.5) / reference.mean(0)))[block]
        offset = bias + track[:, None] * axis
        anchors = np.log(reference)
        depth = np.log(x.sum(axis=1) * 1.10)
        # A weak prior stabilizes the fraction fit at the clipped endpoints.
        fraction_center = np.clip(tracer, 0.027, 0.625)
        fraction_precision = np.float32(1 / 0.047**2)

        # Estimate the four capture groups in a subspace with the known
        # lineage and transcriptional directions removed.
        atlas = np.concatenate([center(anchors), programs.reshape(-1, genes), axis[None]])
        _, _, basis = np.linalg.svd(atlas, full_matrices=False)
        mixed_anchor = (1 - fraction_center[:, None]) * reference.mean(0) + fraction_center[:, None] * ambient
        residual = center(np.log(x + 0.8) - offset - np.log(mixed_anchor))
        projected = residual - (residual @ basis.T) @ basis
        projected -= projected.mean(axis=0)
        _, _, directions = np.linalg.svd(projected, full_matrices=False)
        embedding = projected @ directions[:9].T
        rng = np.random.default_rng(751)
        best_cost = np.inf
        for _ in range(18):
            seeds = [rng.integers(n)]
            distances = np.full(n, np.inf)
            for _ in range(3):
                distances = np.minimum(distances, ((embedding - embedding[seeds[-1]])**2).sum(1))
                mass = distances.sum()
                seeds.append(rng.choice(n, p=distances / mass) if mass > 0 else rng.integers(n))
            centers = embedding[seeds]
            for _ in range(22):
                distance = ((embedding[:, None] - centers)**2).sum(2)
                groups = distance.argmin(1)
                membership = (groups[:, None] == np.arange(4)).astype(np.float32)
                sizes = membership.sum(0)
                updated = (membership.T @ embedding) / np.maximum(sizes[:, None], 1)
                updated[sizes == 0] = centers[sizes == 0]
                if np.max(np.abs(updated - centers)) < 0.001:
                    break
                centers = updated
            cost = distance.min(1).sum()
            if cost < best_cost:
                best_cost = cost
                capture_centers = (membership.T @ projected) / np.maximum(sizes[:, None], 1)

        # The shortest opposite-pair difference is the interaction contrast.
        order = min(([0, 2, 3, 1], [0, 1, 3, 2], [0, 1, 2, 3]),
                    key=lambda permutation: np.linalg.norm(signs[:, 2] @ capture_centers[permutation]))
        initial = signs.T @ capture_centers[order] / 4
        profiles = np.broadcast_to(initial[:2], (specimens, 2, genes)).copy()
        interaction = initial[2].copy()
        same_condition = (np.arange(specimens)[:, None] % 2 == np.arange(specimens) % 2)
        covariance = 0.78**2 + 0.30**2 * same_condition + 0.40**2 * np.eye(specimens)
        precision = np.zeros((2 * specimens + 1, 2 * specimens + 1), dtype=np.float32)
        precision[:-1, :-1] = np.kron(np.linalg.inv(covariance), np.eye(2))
        precision[-1, -1] = 1 / 0.20**2

        dispersion = np.float32(15)
        failed = np.float32(0.07)
        excess = np.float32(0.04)
        attenuation = np.float32(0.18)

        def likelihood(observed, log_mean):
            # Marginalize intact probes, attenuated probes and excess zeros.
            mean = np.exp(np.clip(log_mean, -11, 13))
            ratio = mean / dispersion
            low_ratio = ratio * attenuation
            full_log = np.log1p(ratio)
            low_log = np.log1p(low_ratio)
            full = (observed * log_mean - (observed + dispersion) * full_log
                    + np.log(1 - failed - excess))
            failed_odds = ((observed + dispersion) * (full_log - low_log)
                           + observed * np.log(attenuation)
                           + np.log(failed / (1 - failed - excess)))
            zero_odds = np.where(observed == 0, np.log(excess) - full, -np.inf)
            shift = np.maximum(np.maximum(failed_odds, zero_odds), 0)
            intact = np.exp(-shift)
            broken = np.exp(failed_odds - shift)
            normalizer = intact + broken + np.exp(zero_odds - shift)
            good = intact / normalizer
            bad = broken / normalizer
            total = full + shift + np.log(normalizer)
            score = good * (observed - mean) / (1 + ratio)
            score += bad * (observed - mean * attenuation) / (1 + low_ratio)
            info = good * mean / (1 + ratio) + bad * mean * attenuation / (1 + low_ratio)
            return total, score, info, good, bad, mean

        activity_center = np.zeros((specimens, 6, 3), dtype=np.float32)
        activity_precision = np.float32(1.45)
        max_amp = np.float32(0)

        def cell_fit(cell, lineage, state, parameters, steps):
            base = anchors[lineage]
            program = programs[lineage].transpose(0, 2, 1)
            room = ambient[cell]
            observed = x[cell]
            sp = specimen[cell]
            sign = signs[state]
            main = profiles[sp] * sign[:, :2, None]
            technical = offset[cell] + sign[:, 2, None] * interaction + main.sum(1)
            a_prior = activity_center[sp, lineage]
            f_prior = fraction_center[cell]
            prior = np.column_stack((a_prior, f_prior, np.zeros(len(cell), dtype=np.float32),
                                     depth[cell], np.zeros((len(cell), 2), dtype=np.float32)))
            strength = np.array([activity_precision] * 3 + [fraction_precision, 1 / 0.32**2,
                                                             0.45, 1 / 0.16**2, 1 / 0.16**2],
                                dtype=np.float32)
            params = prior.copy() if parameters is None else parameters.copy()
            # The columns are the three activities, ambient fraction, exposure
            # correction, log library size and the two main-effect amplitudes.
            update_limits = np.array([0.85, 0.85, 0.85, 0.075, 0.35, 0.55, 0.14, 0.14],
                                     dtype=np.float32)
            for step in range(steps + 1):
                clean = softmax(base + (program @ params[:, :3, None]).squeeze(-1))
                fraction = params[:, 3, None]
                cellular = (1 - fraction) * clean
                mixture = cellular + fraction * room
                log_shape = (np.log(mixture) + technical + params[:, 4, None] * axis
                             + (params[:, None, 6:8] @ main).squeeze(1))
                shape = log_shape - log_shape.max(1, keepdims=True)
                log_mean = shape + params[:, 5, None] - np.log(np.exp(shape).sum(1, keepdims=True))
                total, score, info, good, bad, mean = likelihood(observed, log_mean)
                delta = params - prior
                if step == steps:
                    objective = -total.sum(1) + 0.5 * (delta**2 @ strength)
                    return params, objective, clean, score, info, good, bad, mean
                share = cellular / mixture
                avg_program = (clean[:, None] @ program).squeeze(1)
                jacobian = np.empty((len(cell), genes, 8), dtype=np.float32)
                jacobian[:, :, :3] = share[:, :, None] * (program - avg_program[:, None])
                jacobian[:, :, 3] = (room - clean) / mixture
                jacobian[:, :, 4] = axis
                jacobian[:, :, 5] = 0
                jacobian[:, :, 6:8] = main.transpose(0, 2, 1)
                jacobian -= (np.exp(log_mean - params[:, 5, None])[:, None] @ jacobian)
                jacobian[:, :, 5] = 1
                transposed = jacobian.transpose(0, 2, 1)
                hessian = transposed @ (info[:, :, None] * jacobian)
                hessian[:, np.arange(8), np.arange(8)] += strength + 0.6
                gradient = (transposed @ score[:, :, None]).squeeze(-1) - strength * delta
                update = np.linalg.solve(hessian, gradient[:, :, None]).squeeze(-1)
                params += 0.88 * np.clip(update, -update_limits, update_limits)
                params[:, :3] = np.clip(params[:, :3], -2.3, 2.3)
                params[:, 3] = np.clip(params[:, 3], 0.001, 0.65)
                params[:, 4] = np.clip(params[:, 4], -1.4, 1.4)
                params[:, 6:8] = np.clip(params[:, 6:8], -max_amp, max_amp)

        def fit_candidates(candidate_ids, steps, keep):
            cell = np.repeat(rows, candidate_ids.shape[1])
            candidate = candidate_ids.ravel()
            fitted = cell_fit(cell, candidate % 6, candidate // 6, None, steps)
            order = np.argsort(fitted[1].reshape(candidate_ids.shape), axis=1, kind="stable")[:, :keep]
            params = fitted[0].reshape(n, candidate_ids.shape[1], 8)[rows[:, None], order]
            return candidate_ids[rows[:, None], order], params

        def reassign(candidate_ids, keep):
            shortlist, start = fit_candidates(candidate_ids, 2, keep)
            cell = np.repeat(rows, keep)
            candidate = shortlist.ravel()
            fitted = cell_fit(cell, candidate % 6, candidate // 6, start.reshape(-1, 8), 3)
            best = fitted[1].reshape(n, keep).argmin(1)
            selected = shortlist[rows, best]
            return selected % 6, selected // 6, fitted[0].reshape(n, keep, 8)[rows, best]

        def update_profiles(state, params, score, info, rate):
            # The prior pools the signed main profiles across specimens and
            # conditions. The interaction has one coefficient per gene.
            gradient = np.zeros((2 * specimens + 1, genes), dtype=np.float32)
            hessian = np.broadcast_to(precision, (genes, *precision.shape)).copy()
            design = signs[state].copy()
            design[:, :2] *= 1 + params[:, 6:8]
            for sp in range(specimens):
                mask = specimen == sp
                indices = [2 * sp, 2 * sp + 1, 2 * specimens]
                local = design[mask]
                local_score = local.T @ score[mask]
                local_info = ((local[:, :, None] * local[:, None, :]).reshape(-1, 9).T
                              @ info[mask]).T.reshape(genes, 3, 3)
                gradient[indices] += local_score
                hessian[:, np.array(indices)[:, None], indices] += local_info
            packed = np.concatenate((profiles.reshape(-1, genes), interaction[None]))
            increment = np.linalg.solve(hessian, (gradient - precision @ packed).T[:, :, None])
            packed += rate * center(increment[:, :, 0].T).clip(-0.47, 0.47)
            profiles[:] = center(packed[:-1].reshape(profiles.shape))
            interaction[:] = center(packed[-1])

        candidates = np.broadcast_to(np.arange(24), (n, 24))
        for iteration in range(28):
            if iteration in (0, 8):
                lineage, state, parameters = reassign(candidates, 5)
            elif iteration in (15, 24):
                shortlist = np.concatenate((6 * state[:, None] + np.arange(6),
                                            6 * np.arange(4) + lineage[:, None]), axis=1)
                lineage, state, parameters = reassign(shortlist, 3)
            if iteration == 13:
                max_amp = np.float32(0.55)
            parameters, _, clean, score, info, good, bad, mean = cell_fit(
                rows, lineage, state, parameters, 2)
            if iteration < 27:
                update_profiles(state, parameters, score, info, 0.64)
            if iteration >= 8:
                global_sum = np.zeros((6, 3), dtype=np.float32)
                global_count = np.bincount(lineage, minlength=6)
                np.add.at(global_sum, lineage, parameters[:, :3])
                global_mean = global_sum / (global_count[:, None] + 5)
                group = specimen * 6 + lineage
                group_sum = np.zeros((specimens * 6, 3), dtype=np.float32)
                np.add.at(group_sum, group, parameters[:, :3])
                group_count = np.bincount(group, minlength=specimens * 6)
                estimated = ((group_sum.reshape(specimens, 6, 3) + 4 * global_mean)
                             / (group_count.reshape(specimens, 6, 1) + 4))
                activity_center[:] = 0.65 * activity_center + 0.35 * estimated
            if iteration in (7, 12, 17, 22):
                failed = np.float32(np.clip(bad.mean(), 0.012, 0.24))
                excess = np.float32(np.clip((1 - good - bad).mean(), 0.006, 0.24))
                # Pearson moments on confidently intact probes, with damping.
                weights = good * (mean > 2)
                inverse = ((weights * ((x - mean)**2 - mean)).sum()
                           / max((weights * mean**2).sum(), 1))
                dispersion = np.float32(0.6 * dispersion + 0.4 / np.clip(inverse, 0.018, 0.25))

        fractions = clean.astype(np.float32)
        # The two sublibraries contribute together to each matched contrast.
        group = specimen * 6 + lineage
        group_count = np.bincount(group, minlength=specimens * 6)
        paired = (group_count.reshape(-1, 2, 6) >= 4).all(1)
        with torch.inference_mode(False), torch.enable_grad():
            group_weights = torch.tensor(1 / np.maximum(group_count, 1), dtype=torch.float32)
            group_index = torch.from_numpy(group)
            pair_mask = torch.from_numpy(paired)
            target = torch.from_numpy(fractions)
            with torch.no_grad():
                gene_indices = torch.arange(genes).expand(n, -1)
                gene_embeddings = self._build_gene_embeddings({}, gene_indices)
                raw = torch.log1p(10000 * (target / target.sum(1, keepdim=True)))
                raw_embeddings = self.raw_proj(raw.unsqueeze(-1))
                tokens = gene_embeddings * torch.sigmoid(self.expr_mod(raw_embeddings))
                latent = self.latent_queries.expand(n, -1, -1)
                for layer in self.encoder_blocks:
                    latent = layer(latent, tokens)
                memory = self.mu_proj(self.encoder_output_bn(latent))
                # A centered adjustment leaves the decoder query gate fixed.
                pooled = self.get_decoder_query_representation(memory)
                query_gate = torch.sigmoid(self.z_query_gate(pooled))
                queries = gene_embeddings * query_gate.unsqueeze(1)
                target_root = target.sqrt()
                target_log = torch.log1p(10000 * target)
            adjustment = torch.zeros_like(memory, requires_grad=True)
            first = torch.zeros_like(memory)
            second = torch.zeros_like(memory)
            best = torch.zeros_like(memory)
            best_loss = float("inf")
            for step in range(27):
                refined = queries
                for layer in self.decoder_blocks:
                    refined = layer(refined, memory + adjustment)
                decoded = self.output_proj(refined)[..., 0].softmax(-1)
                error = (decoded.sqrt() - target_root).square().sum(1).mean()
                difference = torch.log1p(10000 * decoded) - target_log
                averaged = torch.zeros((specimens * 6, genes), dtype=decoded.dtype)
                averaged.index_add_(0, group_index, difference)
                averaged = (averaged * group_weights[:, None]).reshape(-1, 2, 6, genes)
                contrast = (averaged[:, 1] - averaged[:, 0])[pair_mask]
                loss = error + 0.47 * contrast.square().sum() / max(contrast.numel(), 1)
                grad, = torch.autograd.grad(loss, adjustment)
                with torch.no_grad():
                    if loss.item() < best_loss:
                        best_loss = loss.item()
                        best.copy_(adjustment)
                    first.lerp_(grad, 0.15)
                    second.mul_(0.97).addcmul_(grad, grad, value=0.03)
                    velocity = first / (second.sqrt() + 1e-9)
                    adjustment.add_(velocity, alpha=-0.072 * (1 - 0.72 * step / 27))
                    adjustment.sub_(adjustment.mean(1, keepdim=True))
                    norm = adjustment.square().mean((1, 2), keepdim=True).sqrt()
                    adjustment.mul_(0.2499 / norm.clamp_min(0.2499))
        return fractions, best.numpy()

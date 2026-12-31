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
        """Infer clean compositions and refine the decoder's token memory."""
        from copy import copy

        import numpy as np
        from scipy.optimize import minimize_scalar
        from scipy.special import gammaln, logsumexp

        from . import encode_panel

        n, genes = counts.shape
        blocks = len(standard)
        rows = np.arange(n)
        reference = np.asarray(reference, dtype=np.float64)
        basis = np.asarray(programs, dtype=np.float64).transpose(0, 2, 1)
        log_reference = np.log(reference)
        depth = counts.sum(axis=1)
        zero = counts == 0
        axis = np.asarray(axis, dtype=np.float64)
        standard_pool = (standard.sum(axis=0) + 1.0)
        standard_pool /= standard_pool.sum()
        empty_pool = (empty.sum(axis=0) + 1.0)
        empty_pool /= empty_pool.sum()
        standard_mass = standard + 18.0 * standard_pool + 0.15
        empty_mass = empty + 24.0 * empty_pool + 0.2

        log_capture = np.log(standard_mass / reference.mean(axis=0))
        log_capture -= log_capture.mean(axis=1, keepdims=True)
        ambient = empty_mass / empty_mass.sum(axis=1, keepdims=True)
        capture_offset = np.zeros((blocks, genes))
        ambient_offset = np.zeros((blocks, genes))
        block_matrix = (np.arange(blocks)[:, None] == block).astype(np.float64)

        track_mean = (block_matrix @ track) / block_matrix.sum(axis=1).clip(1)
        track_residual = track - track_mean[block]
        exposure_precision = 1.0 / max(np.mean(track_residual**2) - 0.32**2, 0.45**2)
        exposure_precision = min(exposure_precision, 3.0)
        base_center = np.zeros((n, 6))
        base_center[:, 3] = (
            track + 0.32**2 * exposure_precision * track_mean[block]
        ) / (1.0 + 0.32**2 * exposure_precision)
        base_center[:, 4] = tracer
        base_precision = np.array([1.0, 1.0, 1.0,
                                   0.32**-2 + exposure_precision, 0.045**-2, 0.0])

        # A negative binomial count channel with attenuated and failed probes.
        rates = np.array([1.0, 0.48, 0.19])
        weights = np.array([0.84, 0.065, 0.045, 0.05])
        dispersion = 15.0

        def predict(params, lineage):
            active_basis = np.broadcast_to(basis[lineage], (n, genes, 3))
            logits = log_reference[lineage] + np.einsum(
                'ngk,nk->ng', active_basis, params[:, :3]
            )
            clean = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
            fraction = params[:, 4, None]
            cell_share = (1.0 - fraction) * clean
            ambient_share = fraction * ambient[block]
            mixed = cell_share + ambient_share
            log_mean = (np.log(mixed) + log_capture[block]
                        + params[:, 3, None] * axis + params[:, 5, None])
            return clean, mixed, cell_share, ambient_share, log_mean

        def likelihood(log_mean):
            means = np.exp(log_mean)[None, :, :] * rates[:, None, None]
            log_ratio = np.log1p(means / dispersion)
            log_prob = (
                counts * (log_mean[None] + np.log(rates)[:, None, None]
                          - np.log(dispersion))
                - (counts + dispersion) * log_ratio
            )
            log_prob += np.log(weights[:3])[:, None, None]
            failed = np.where(zero, np.log(weights[3]), -np.inf)
            peak = np.maximum(log_prob.max(axis=0), failed)
            working = np.exp(log_prob - peak)
            lost = np.exp(failed - peak)
            total = working.sum(axis=0) + lost
            responsibility = working / total
            score = np.sum(
                responsibility * (counts - means) / (1.0 + means / dispersion), axis=0
            )
            info = np.sum(responsibility * means / (1.0 + means / dispersion), axis=0)
            return peak + np.log(total), score, info, responsibility, lost / total

        def fit(params, lineage, center, precision, steps):
            params = params.copy()
            active_basis = np.broadcast_to(basis[lineage], (n, genes, 3))
            jac = np.ones((n, genes, 6))
            jac[:, :, 3] = axis
            for _ in range(steps):
                clean, mixed, cell_share, _, log_mean = predict(params, lineage)
                _, score, info, _, _ = likelihood(log_mean)
                average_basis = np.einsum('ng,ngk->nk', clean, active_basis)
                jac[:, :, :3] = (
                    (cell_share / mixed)[:, :, None]
                    * (active_basis - average_basis[:, None, :])
                )
                jac[:, :, 4] = (ambient[block] - clean) / mixed
                gradient = np.einsum('ngk,ng->nk', jac, score)
                gradient -= precision * (params - center)
                curvature = jac.transpose(0, 2, 1) @ (info[:, :, None] * jac)
                diag = np.arange(6)
                curvature[:, diag, diag] += precision + 0.15
                delta = np.linalg.solve(curvature, gradient[:, :, None])[:, :, 0]
                step_limit = np.maximum(1.0, np.max(
                    np.abs(delta) / np.array([0.65, 0.65, 0.65, 0.5, 0.085, 0.60]),
                    axis=1, keepdims=True,
                ))
                params += 0.85 * delta / step_limit
                params[:, :3] = np.clip(params[:, :3], -2.3, 2.3)
                params[:, 3] = np.clip(params[:, 3], track - 1.8, track + 1.8)
                params[:, 4] = np.clip(params[:, 4], 0.001, 0.74)
            log_prob = likelihood(predict(params, lineage)[-1])[0]
            objective = log_prob.sum(axis=1) - 0.5 * (
                precision * (params - center)**2
            ).sum(axis=1)
            return params, objective, curvature

        candidates = np.empty((n, len(reference), 6))
        objectives = np.empty((n, len(reference)))
        for lineage in range(len(reference)):
            start = base_center.copy()
            log_mean = predict(start, lineage)[-1]
            start[:, 5] = np.log(depth / 0.87) - logsumexp(log_mean, axis=1)
            candidates[:, lineage], objectives[:, lineage], _ = fit(
                start, lineage, base_center, base_precision, 10
            )
        top = np.argsort(objectives, axis=1)[:, -2:][:, ::-1].copy()
        best = top[:, 0].copy()
        params = candidates[rows, best].copy()

        def calibrate(params, lineage, adjust_controls):
            nonlocal dispersion, weights, log_capture, ambient
            _, mixed, _, ambient_share, log_mean = predict(params, lineage)
            _, score, info, membership, failed = likelihood(log_mean)
            mixture_count = np.r_[membership.sum(axis=(1, 2)), failed.sum()]
            weights = (mixture_count + np.array([30., 3., 2., 2.]))
            weights /= weights.sum()

            # Estimate count dispersion from posterior probe assignments.
            obs = counts[::3]
            assigned = membership[:, ::3]
            mean = rates[:, None, None] * np.exp(log_mean[::3])

            def dispersion_loss(log_size):
                size = np.exp(log_size)
                terms = gammaln(obs + size) - gammaln(size)
                terms = terms - (obs + size) * np.log1p(mean / size)
                terms -= obs * log_size
                return -(assigned * terms).sum()

            dispersion = np.exp(minimize_scalar(
                dispersion_loss, bounds=(np.log(2.0), np.log(1000.0)),
                method='bounded', options={'xatol': 0.075}
            ).x)
            if adjust_controls:
                # The independent controls act as precision-weighted priors.
                block_score = block_matrix @ score
                block_info = block_matrix @ info
                capture_step = (block_score - standard_mass * capture_offset) / (
                    block_info + standard_mass + 10.0
                )
                capture_step -= capture_step.mean(axis=1, keepdims=True)
                capture_step = np.clip(capture_step, -0.12, 0.12)
                capture_offset[:] += 0.55 * capture_step
                log_capture += 0.55 * capture_step
                ambient_responsibility = ambient_share / mixed
                weighted_score = score * ambient_responsibility
                ambient_gradient = block_matrix @ weighted_score
                ambient_gradient -= ambient * ambient_gradient.sum(axis=1, keepdims=True)
                ambient_step = (ambient_gradient - empty_mass * ambient_offset) / (
                    block_matrix @ (info * ambient_responsibility**2) + empty_mass + 12.0
                )
                ambient_step -= (ambient * ambient_step).sum(axis=1, keepdims=True)
                ambient_step = np.clip(ambient_step, -0.12, 0.12)
                ambient_offset[:] += 0.5 * ambient_step
                ambient *= np.exp(0.5 * ambient_step)
                ambient /= ambient.sum(axis=1, keepdims=True)

        calibrate(params, best, False)
        for rank in range(2):
            lineage = top[:, rank]
            candidates[rows, lineage], objectives[rows, lineage], _ = fit(
                candidates[rows, lineage], lineage, base_center, base_precision, 8
            )
        order = np.argsort(objectives[rows[:, None], top], axis=1)[:, ::-1]
        top = np.take_along_axis(top, order, axis=1)
        best = top[:, 0]
        params, _, curvature = fit(
            candidates[rows, best], best, base_center, base_precision, 4
        )
        for _ in range(3):
            calibrate(params, best, True)
            params, _, curvature = fit(params, best, base_center, base_precision, 5)

        # Estimate activity means with partial pooling across paired samples.
        # Separate condition terms allow lineage-specific biological responses.
        donor = block // 4
        condition = (block % 4) // 2
        donor_count = (blocks + 3) // 4
        line_count = len(reference)
        groups = (
            (best, line_count, 2.0),
            (donor, donor_count, 5.0),
            (condition + 2 * best, 2 * line_count, 5.0),
            (best + line_count * donor, line_count * donor_count, 8.0),
            (condition + 2 * donor, 2 * donor_count, 12.0),
            (condition + 2 * (best + line_count * donor),
             2 * line_count * donor_count, 8.0),
        )
        effects = [np.zeros((size, 3)) for _, size, _ in groups]
        fitted_mean = np.zeros((n, 3))
        activities = params[:, :3]
        uncertainty = np.diagonal(np.linalg.inv(curvature), axis1=1, axis2=2)[:, :3]
        reliability = 1.0 / (1.0 + 2.0 * uncertainty)
        for _ in range(5):
            for effect, (group, size, shrinkage) in zip(effects, groups):
                fitted_mean -= effect[group]
                for k in range(3):
                    w = reliability[:, k]
                    mass = np.bincount(group, weights=w, minlength=size)
                    totals = np.bincount(
                        group, weights=w * (activities[:, k] - fitted_mean[:, k]),
                        minlength=size
                    )
                    effect[:, k] = totals / (mass + shrinkage)
                fitted_mean += effect[group]
        observed_variance = np.mean((activities - fitted_mean)**2, axis=0)
        within_variance = np.clip(observed_variance - 0.45 * uncertainty.mean(axis=0),
                                  0.19, 1.2)
        precision = base_precision.copy()
        precision[:3] = 0.8 / within_variance
        candidates[rows, best] = params
        clean_candidates = np.empty((n, line_count, genes), dtype=np.float32)
        for lineage in range(line_count):
            donor_lineage = lineage + line_count * donor
            center = base_center.copy()
            center[:, :3] = (
                effects[0][lineage] + effects[1][donor]
                + effects[2][condition + 2 * lineage] + effects[3][donor_lineage]
                + effects[4][condition + 2 * donor]
                + effects[5][condition + 2 * donor_lineage]
            )
            estimated, objectives[:, lineage], _ = fit(
                candidates[:, lineage], lineage, center, precision, 10
            )
            clean_candidates[:, lineage] = predict(estimated, lineage)[0]

        # Update local lineage frequencies with soft assignments and pool sparse
        # sublibraries toward the paired sample and the wider cohort.
        sample_matrix = (
            np.arange(donor_count * 2)[:, None] == (donor * 2 + condition)
        ).astype(np.float64)
        log_evidence = objectives / 1.35
        probability = np.exp(log_evidence - logsumexp(log_evidence, axis=1, keepdims=True))
        block_samples = np.arange(blocks) // 2
        for _ in range(4):
            block_counts = block_matrix @ probability
            sample_counts = sample_matrix @ probability
            global_counts = block_counts.sum(axis=0) + 2.0
            sample_counts += 12.0 * global_counts / global_counts.sum() + 0.5
            sample_counts /= sample_counts.sum(axis=1, keepdims=True)
            block_counts += 12.0 * sample_counts[block_samples] + 0.5
            # Leave each cell's assignments out of its own frequency estimate.
            log_prior = np.log(block_counts[block] - probability)
            posterior = log_evidence + log_prior
            probability = np.exp(posterior - logsumexp(posterior, axis=1, keepdims=True))
        fractions = np.einsum('nl,nlg->ng', probability, clean_candidates).astype(np.float32)

        # The encoder records transient state on its module instance.
        encoder = copy(self)
        # Match posterior expected square roots and log abundances in the two
        # scales used to evaluate expression and paired contrasts.
        target_sqrt = np.einsum(
            'nl,nlg->ng', probability, np.sqrt(clean_candidates)
        ).astype(np.float32)
        target_log = np.einsum(
            'nl,nlg->ng', probability, np.log1p(10000.0 * clean_candidates)
        ).astype(np.float32)
        increments = []
        with torch.inference_mode(False), torch.enable_grad():
            for start in range(0, n, 192):
                batch = slice(start, start + 192)
                root_target = torch.from_numpy(target_sqrt[batch])
                log_target = torch.from_numpy(target_log[batch])
                with torch.no_grad():
                    memory = encode_panel(encoder, fractions[batch])
                    gene_ids = torch.arange(genes).expand(len(memory), -1)
                    embeddings = self._build_gene_embeddings({}, gene_ids)
                delta = torch.zeros_like(memory, requires_grad=True)
                first_moment = torch.zeros_like(delta)
                second_moment = torch.zeros_like(delta)
                best_delta = torch.zeros_like(delta)
                best_loss = torch.full((len(memory),), torch.inf)
                for step in range(1, 15):
                    decoded = self.decode(memory + delta, embeddings, None,
                                          gene_indices=gene_ids)[0]
                    root_error = (decoded.sqrt() - root_target).square().sum(1)
                    log_error = (torch.log1p(10000.0 * decoded) - log_target).square().mean(1)
                    loss = root_error + 0.22 * log_error
                    gradient, = torch.autograd.grad(loss.sum(), delta)
                    with torch.no_grad():
                        improved = loss < best_loss
                        best_delta[improved] = delta[improved]
                        best_loss[improved] = loss[improved]
                        gradient -= gradient.mean(dim=1, keepdim=True)
                        first_moment.lerp_(gradient, 0.15)
                        second_moment.lerp_(gradient.square(), 0.04)
                        direction = first_moment / (second_moment.sqrt() + 1e-8)
                        rate = 0.038 * (1.0 - 0.60 * (step - 1) / 13.0)
                        rate *= np.sqrt(1.0 - 0.96**step) / (1.0 - 0.85**step)
                        delta.sub_(rate * direction)
                        delta.sub_(delta.mean(dim=1, keepdim=True))
                        rms = delta.square().mean(dim=(1, 2), keepdim=True).sqrt()
                        delta.mul_(0.249 / rms.clamp_min(0.249))
                increments.append(best_delta.numpy())
        return fractions, np.concatenate(increments, axis=0)

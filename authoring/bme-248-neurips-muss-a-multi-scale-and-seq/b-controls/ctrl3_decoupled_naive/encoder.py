
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from layers import PeakGeneDistanceBias, PeakGeneLayer, PeakSelfAttnLayer, PoissonCountHead, compute_peak_gene_dist


LAYER_TYPES = ("peak_self_attn", "isab")


@dataclass
class PanelConfig:
    d_model: int = 2048
    d_input: int = 3072
    layer_types: str = "peak_self_attn,isab,isab"
    num_heads: int = 16
    dropout: float = 0.1
    ffn_mult: int = 2
    num_rbf_kernels: int = 32
    rpe_hidden_dim: int = 64
    dist_mask_value: float = -35.0


def parse_layer_types(value: str) -> List[str]:
    types = [t.strip() for t in str(value).split(",") if t.strip()]
    if not types or any(t not in LAYER_TYPES for t in types):
        raise ValueError(f"layer_types must be a comma-separated list of {LAYER_TYPES}, got {value!r}")
    if types.count("isab") == 0:
        raise ValueError("Panel needs at least one isab layer")
    return types


class PanelEncoder(nn.Module):
    """Encoder with parameter names matching the released checkpoints."""

    def __init__(self, cfg: PanelConfig, dictionary, pretrained_peak_emb: Tensor, pretrained_gene_emb: Tensor):
        super().__init__()
        self.cfg = cfg
        self.pad_idx = int(dictionary.pad())
        self.n_special = int(dictionary.n_special)
        self.num_peaks = int(pretrained_peak_emb.shape[0])
        self.num_genes = int(pretrained_gene_emb.shape[0])
        if len(dictionary) != self.n_special + self.num_peaks:
            raise ValueError(f"vocab size {len(dictionary)} != n_special + n_peaks ({self.n_special} + {self.num_peaks})")
        D_in, D = int(cfg.d_input), int(cfg.d_model)
        for name, emb in (("peak", pretrained_peak_emb), ("gene", pretrained_gene_emb)):
            if emb.ndim != 2 or emb.shape[1] != D_in:
                raise ValueError(f"{name} embedding must be [N, d_input={D_in}], got {tuple(emb.shape)}")

        # NOTE: module construction order determines random initialization; keep it.
        self.special_embed = nn.Embedding(self.n_special, D_in, padding_idx=self.pad_idx)
        nn.init.trunc_normal_(self.special_embed.weight, std=0.02)
        with torch.no_grad():
            self.special_embed.weight[self.pad_idx].fill_(0.0)
        self.register_buffer("pretrained_peak_emb", pretrained_peak_emb.to(torch.float16), persistent=False)
        self.input_ffn = self._ffn(D_in, D)

        self.encoder_layer_types = parse_layer_types(cfg.layer_types)
        self.n_isab_layers = self.encoder_layer_types.count("isab")

        self.gene_input_ffn = self._ffn(D_in, D)
        self.register_buffer("pretrained_gene_emb", pretrained_gene_emb.to(torch.float16), persistent=False)
        self.dist_bias_module = PeakGeneDistanceBias(
            num_heads=cfg.num_heads,
            n_layers=self.n_isab_layers,
            num_kernels=cfg.num_rbf_kernels,
            hidden_dim=cfg.rpe_hidden_dim,
            mask_value=cfg.dist_mask_value,
        )

        self.encoder_layers = nn.ModuleList()
        for t in self.encoder_layer_types:
            if t == "peak_self_attn":
                self.encoder_layers.append(PeakSelfAttnLayer(D, cfg.num_heads, dropout=cfg.dropout, ffn_mult=cfg.ffn_mult))
            else:
                self.encoder_layers.append(PeakGeneLayer(D, cfg.num_heads, dropout=cfg.dropout, ffn_mult=cfg.ffn_mult))

    @staticmethod
    def _ffn(d_in: int, d_out: int) -> nn.Sequential:
        ffn = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_out), nn.GELU(), nn.Linear(d_out, d_out))
        nn.init.zeros_(ffn[1].bias)
        nn.init.zeros_(ffn[3].bias)
        return ffn

    def _build_peak_repr(self, src_tokens: Tensor, peak_padding_mask: Tensor) -> Tensor:
        src_long = src_tokens.to(torch.long)
        is_peak = src_long >= self.n_special
        special_idx = src_long.clamp(min=0, max=self.n_special - 1)
        peak_id = (src_long - self.n_special).clamp(min=0, max=self.num_peaks - 1)

        special_emb = self.special_embed(special_idx)
        with torch.no_grad():
            peak_emb_fixed = F.embedding(peak_id, self.pretrained_peak_emb)
        peak_emb_fixed = peak_emb_fixed.to(dtype=special_emb.dtype)

        x_emb = torch.where(is_peak.unsqueeze(-1), peak_emb_fixed, special_emb)
        x_emb = x_emb.masked_fill(peak_padding_mask.unsqueeze(-1), 0.0)
        return self.input_ffn(x_emb.to(self.special_embed.weight.dtype))

    def _build_gene_repr(self, batch_size: int, device: torch.device, gene_idx: Optional[Tensor] = None) -> Tensor:
        with torch.no_grad():
            emb = self.pretrained_gene_emb
            if gene_idx is not None:
                emb = emb.index_select(0, gene_idx.to(device=emb.device, dtype=torch.long))
            gene_emb_fixed = emb.unsqueeze(0).expand(batch_size, -1, -1)
            gene_emb_fixed = gene_emb_fixed.to(device=device, dtype=self.special_embed.weight.dtype)
        return self.gene_input_ffn(gene_emb_fixed)

    def encode(
        self,
        src_tokens: Tensor,  # [B, T] peak ids + n_special (or special tokens)
        peak_padding_mask: Tensor,  # [B, T], True = padding
        peak_chrom_id: Tensor,
        peak_start: Tensor,
        peak_end: Tensor,
        gene_chrom_id: Tensor,  # [G]
        gene_tss: Tensor,  # [G]
        gene_idx: Optional[Tensor] = None,  # optional subset of genes to model
    ) -> Tuple[Tensor, Tensor]:
        """Returns (peak_repr [B, T, D], gene_repr [B, G', D])."""
        peak_padding_mask = peak_padding_mask.to(torch.bool)
        if gene_idx is not None:
            gene_chrom_id = gene_chrom_id.index_select(0, gene_idx.to(gene_chrom_id.device))
            gene_tss = gene_tss.index_select(0, gene_idx.to(gene_tss.device))
        n_genes = int(gene_tss.numel())
        B, T = src_tokens.shape
        device = src_tokens.device

        if T == 0:  # a cell without peaks: genes only see their own embedding
            gene_repr = self._build_gene_repr(B, device, gene_idx)
            return src_tokens.new_zeros((B, 0, self.cfg.d_model), dtype=gene_repr.dtype), gene_repr

        peak_gene_dist = compute_peak_gene_dist(peak_chrom_id, peak_start, peak_end, gene_chrom_id, gene_tss, peak_padding_mask)
        # never let a row be fully masked (keeps the softmax finite)
        attn_padding_mask = peak_padding_mask
        all_pad = attn_padding_mask.all(dim=1)
        if bool(all_pad.any()):
            attn_padding_mask = attn_padding_mask.clone()
            attn_padding_mask[all_pad, 0] = False

        x = self._build_peak_repr(src_tokens, peak_padding_mask)
        attn_bias = self.dist_bias_module(peak_gene_dist, peak_padding_mask=attn_padding_mask).view(
            B, self.n_isab_layers, self.cfg.num_heads, T, n_genes
        )
        gene_repr = self._build_gene_repr(B, device, gene_idx)

        isab_i = 0
        for layer_type, layer in zip(self.encoder_layer_types, self.encoder_layers):
            if layer_type == "peak_self_attn":
                x = layer(x, key_padding_mask=attn_padding_mask)
            else:
                x, gene_repr = layer(x, gene_repr, peak_padding_mask=attn_padding_mask, dist_bias=attn_bias[:, isab_i])
                isab_i += 1
        return x, gene_repr




class PanelGEXModel(PanelEncoder):
    """Panel encoder + gene-wise Poisson head predicting the raw count of every gene."""

    def __init__(self, cfg, dictionary, pretrained_peak_emb, pretrained_gene_emb):
        super().__init__(cfg, dictionary, pretrained_peak_emb, pretrained_gene_emb)
        if self.encoder_layer_types[-1] != "isab":
            raise ValueError("PanelGEX reads genes from the last layer, which must be an isab layer")
        self.pred_head = PoissonCountHead(cfg.d_model)

    def forward(
        self,
        src_tokens,
        peak_padding_mask,
        peak_chrom_id,
        peak_start,
        peak_end,
        gene_chrom_id,
        gene_tss,
        unseen_gene_mask: Optional[Tensor] = None,
        **unused,
    ) -> Tensor:
        """Predicted Poisson rate per gene: [B, G] in eval mode.

        In training mode, genes flagged in ``unseen_gene_mask`` (TSS inside a held-out
        sequence fold) are removed from the model entirely and the output is [B, G_seen].
        """
        gene_idx = None
        if unseen_gene_mask is not None and self.training:
            um = unseen_gene_mask.to(dtype=torch.bool).view(-1)
            if int(um.numel()) != self.num_genes:
                raise ValueError(f"unseen_gene_mask has {int(um.numel())} entries, expected {self.num_genes}")
            gene_idx = torch.nonzero(~um, as_tuple=False).view(-1).contiguous()
        _, gene_repr = self.encode(
            src_tokens, peak_padding_mask, peak_chrom_id, peak_start, peak_end, gene_chrom_id, gene_tss, gene_idx=gene_idx
        )
        return self.pred_head(gene_repr)

    def reconstruct(self, batch):
        """Decoupled naive solver: calls profiles(), ignores ambient/gains/spatial coupling/cell-size."""
        import numpy as np
        from scipy.special import logsumexp
        import assay

        A, R = assay.profiles(self, batch["panel"])
        atac = batch["atac"].astype(np.float64)
        rna = batch["rna"].astype(np.float64)
        measured = batch["measured"]
        N, H, _, _ = atac.shape
        K = A.shape[0]

        ll_a = np.einsum("nhwp,kp->nhwk", atac, np.log(np.clip(A, 1e-12, None)))
        pa = np.exp(ll_a - logsumexp(ll_a, axis=-1, keepdims=True))

        # Build pose coordinate tables for H
        tr_tab = np.zeros((72, H, H), dtype=np.int64)
        tc_tab = np.zeros((72, H, H), dtype=np.int64)
        nr, nc = np.meshgrid(np.arange(H), np.arange(H), indexing="ij")
        for j in range(72):
            turn, step = divmod(j, 9)
            dy, dx = divmod(step, 3)
            r1 = nr
            c1 = (H - 1 - nc) if turn >= 4 else nc
            r2, c2 = r1, c1
            for _ in range(turn % 4):
                r2, c2 = H - 1 - c2, r2
            tr_tab[j] = r2 + (dy - 1)
            tc_tab[j] = c2 + (dx - 1)

        pose = np.zeros((N, 3), dtype=np.int64)
        ll_tot = ll_a.copy()
        for m in range(3):
            Rm = assay.unit(R[:, measured[m]])
            ll_m = np.einsum("nhwm,km->nhwk", rna[:, m], np.log(np.clip(Rm, 1e-12, None)))
            pm = np.exp(ll_m - logsumexp(ll_m, axis=-1, keepdims=True))
            scores = np.zeros((N, 72), dtype=np.float64)
            for j in range(72):
                ar, ac = tr_tab[j], tc_tab[j]
                valid = (ar >= 0) & (ar < H) & (ac >= 0) & (ac < H)
                vr, vc = np.where(valid)
                tar, tac = ar[valid], ac[valid]
                dot = np.einsum("nvk,nvk->nv", pa[:, tar, tac, :], pm[:, vr, vc, :])
                scores[:, j] = np.log(np.clip(dot, 1e-30, None)).sum(axis=-1)
            best_j = scores.argmax(axis=1)
            pose[:, m] = best_j
            for n in range(N):
                j = best_j[n]
                ar, ac = tr_tab[j], tc_tab[j]
                valid = (ar >= 0) & (ar < H) & (ac >= 0) & (ac < H)
                ll_tot[n, ar[valid], ac[valid]] += ll_m[n, valid]

        p = np.exp(ll_tot - logsumexp(ll_tot, axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        e = np.zeros((N, H, H, 2), dtype=np.float64)
        e[:, :-1, :, 0] = np.clip(1.0 - np.sum(p[:, :-1, :] * p[:, 1:, :], axis=-1), 0.0, 1.0)
        e[:, :, :-1, 1] = np.clip(1.0 - np.sum(p[:, :, :-1] * p[:, :, 1:], axis=-1), 0.0, 1.0)
        return (p, e, pose)

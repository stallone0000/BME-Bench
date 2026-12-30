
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
        """Control 5 (extra-strong competent baseline): ambient-aware + batch-level gain MM +
        2-pass iterative 8x8 pose registration + empirical prior + isotropic Potts BP +
        independent-marginal edge probabilities. Omits per-field gains, cell-size coupling,
        anisotropic coupling, and exact pairwise edge marginals."""
        import numpy as np
        from scipy.special import logsumexp
        import assay

        A, R = assay.profiles(self, batch["panel"])
        atac = batch["atac"].astype(np.float64)
        rna = batch["rna"].astype(np.float64)
        measured = batch["measured"]
        amb = float(batch["ambient"])
        blank_a = batch["blank_a"]
        blank_r = batch["blank_r"]
        N, H, _, _ = atac.shape
        K = A.shape[0]
        S = H + 2

        q_a = (1.0 - amb) * A + amb * blank_a[None, :]
        q_r = []
        for m in range(3):
            Rm = assay.unit(R[:, measured[m]])
            q_r.append((1.0 - amb) * Rm + amb * blank_r[m][None, :])

        raw_ll_a = np.einsum("nhwp,kp->nhwk", atac, np.log(np.clip(q_a, 1e-12, None)))
        tot_a = atac.sum(axis=-1)
        raw_ll_r = np.zeros((N, 3, H, H, K), dtype=np.float64)
        tot_r = rna.sum(axis=-1)
        for m in range(3):
            raw_ll_r[:, m] = np.einsum("nhwm,km->nhwk", rna[:, m], np.log(np.clip(q_r[m], 1e-12, None)))

        def batch_logZ(counts, tots, q, p_site, n_mm=4):
            Xb = counts.sum(axis=(0, 1, 2))
            Wb = np.einsum("nhw,nhwk->k", tots, p_site)
            gb = np.ones(q.shape[1], dtype=np.float64)
            for _ in range(n_mm):
                Zb = q @ gb
                denom = (Wb / np.clip(Zb, 1e-12, None)) @ q
                gb = (Xb + 2.0) / (denom + 2.0)
                gb /= np.exp(np.mean(np.log(np.clip(gb, 1e-6, None))))
            return np.log(np.clip(q @ gb, 1e-12, None))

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
            tr_tab[j] = r2 + (dy - 1) + 1
            tc_tab[j] = c2 + (dx - 1) + 1
        flat_idx = tr_tab.reshape(72, H * H) * S + tc_tab.reshape(72, H * H)

        def score_poses(p_other, lr_prob):
            po_flat = p_other.reshape(N, S * S, K)
            lr_flat = lr_prob.reshape(N, H * H, K)
            sc = np.empty((N, 72), dtype=np.float64)
            for j0 in range(0, 72, 18):
                idx = flat_idx[j0 : j0 + 18]
                dot = np.einsum("njik,nik->nji", po_flat[:, idx, :], lr_flat)
                sc[:, j0 : j0 + 18] = np.log(np.clip(dot, 1e-30, None)).sum(axis=-1)
            return sc

        def run_bp(ll_s, log_pi, beta=1.4, n_iter=8):
            phi = ll_s + log_pi[None, None, None, :]
            m_u = np.zeros_like(phi)
            m_d = np.zeros_like(phi)
            m_l = np.zeros_like(phi)
            m_r = np.zeros_like(phi)
            ebm1 = np.expm1(beta)

            def pmsg(cav):
                mx = logsumexp(cav, axis=-1, keepdims=True)
                out = mx + np.log1p(ebm1 * np.exp(cav - mx))
                return out - logsumexp(out, axis=-1, keepdims=True)

            for _ in range(n_iter):
                m_u[:, 1:, :] = 0.4 * m_u[:, 1:, :] + 0.6 * pmsg(phi[:, :-1, :] + m_u[:, :-1, :] + m_l[:, :-1, :] + m_r[:, :-1, :])
                m_d[:, :-1, :] = 0.4 * m_d[:, :-1, :] + 0.6 * pmsg(phi[:, 1:, :] + m_d[:, 1:, :] + m_l[:, 1:, :] + m_r[:, 1:, :])
                m_l[:, :, 1:] = 0.4 * m_l[:, :, 1:] + 0.6 * pmsg(phi[:, :, :-1] + m_u[:, :, :-1] + m_d[:, :, :-1] + m_l[:, :, :-1])
                m_r[:, :, :-1] = 0.4 * m_r[:, :, :-1] + 0.6 * pmsg(phi[:, :, 1:] + m_u[:, :, 1:] + m_d[:, :, 1:] + m_r[:, :, 1:])

            bel = phi + m_u + m_d + m_l + m_r
            bel -= logsumexp(bel, axis=-1, keepdims=True)
            p_s = np.exp(bel)
            p_s /= p_s.sum(axis=-1, keepdims=True)
            return p_s

        p_u = np.full((N, H, H, K), 1.0 / K, dtype=np.float64)
        lZa = batch_logZ(atac, tot_a, q_a, p_u)
        ll_a = raw_ll_a - tot_a[..., None] * lZa[None, None, None, :]
        ll_r = np.empty_like(raw_ll_r)
        for m in range(3):
            lZr = batch_logZ(rna[:, m], tot_r[:, m], q_r[m], p_u)
            ll_r[:, m] = raw_ll_r[:, m] - tot_r[:, m, :, :, None] * lZr[None, None, None, :]

        p_a_8 = np.full((N, S, S, K), 1.0 / K, dtype=np.float64)
        p_a_8[:, 1 : H + 1, 1 : H + 1] = np.exp(ll_a - logsumexp(ll_a, axis=-1, keepdims=True))
        pose = np.zeros((N, 3), dtype=np.int64)
        for m in range(3):
            lr_p = np.exp(ll_r[:, m] - logsumexp(ll_r[:, m], axis=-1, keepdims=True))
            pose[:, m] = score_poses(p_a_8, lr_p).argmax(axis=1)

        n_idx = np.arange(N)[:, None, None]
        log_pi = np.full(K, -np.log(K), dtype=np.float64)
        for _ in range(2):
            ll_8 = np.zeros((N, S, S, K), dtype=np.float64)
            ll_8[:, 1 : H + 1, 1 : H + 1] = ll_a
            for m in range(3):
                np.add.at(ll_8, (n_idx, tr_tab[pose[:, m]], tc_tab[pose[:, m]]), ll_r[:, m])
            for m in range(3):
                np.add.at(ll_8, (n_idx, tr_tab[pose[:, m]], tc_tab[pose[:, m]]), -ll_r[:, m])
                p_other = run_bp(ll_8, log_pi, beta=1.4, n_iter=6)
                lr_p = np.exp(ll_r[:, m] - logsumexp(ll_r[:, m], axis=-1, keepdims=True))
                pose[:, m] = score_poses(p_other, lr_p).argmax(axis=1)
                np.add.at(ll_8, (n_idx, tr_tab[pose[:, m]], tc_tab[pose[:, m]]), ll_r[:, m])
            p8 = run_bp(ll_8, log_pi, beta=1.4, n_iter=10)
            pi_est = np.clip(p8[:, 1 : H + 1, 1 : H + 1].mean(axis=(0, 1, 2)), 2e-3, None)
            pi_est /= pi_est.sum()
            log_pi = np.log(pi_est)
            lZa = batch_logZ(atac, tot_a, q_a, p8[:, 1 : H + 1, 1 : H + 1])
            ll_a = raw_ll_a - tot_a[..., None] * lZa[None, None, None, :]
            for m in range(3):
                lZr = batch_logZ(rna[:, m], tot_r[:, m], q_r[m], p8[n_idx, tr_tab[pose[:, m]], tc_tab[pose[:, m]]])
                ll_r[:, m] = raw_ll_r[:, m] - tot_r[:, m, :, :, None] * lZr[None, None, None, :]

        p = p8[:, 1 : H + 1, 1 : H + 1].copy()
        p /= p.sum(axis=-1, keepdims=True)
        e = np.zeros((N, H, H, 2), dtype=np.float64)
        e[:, :-1, :, 0] = np.clip(1.0 - np.sum(p[:, :-1, :] * p[:, 1:, :], axis=-1), 0.0, 1.0)
        e[:, :, :-1, 1] = np.clip(1.0 - np.sum(p[:, :, :-1] * p[:, :, 1:], axis=-1), 0.0, 1.0)
        return (p, e, pose)

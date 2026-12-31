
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
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        from scipy.special import logsumexp
        import assay

        A, R = assay.profiles(self, batch["panel"])
        atac = batch["atac"].astype(np.float64)
        rna = batch["rna"].astype(np.float64)
        measured = batch["measured"]
        amb = float(batch["ambient"])
        blank_a = batch["blank_a"]
        blank_r = batch["blank_r"]
        N, H, _, P = atac.shape
        K = A.shape[0]
        M = rna.shape[-1]
        W = 1 if N == 1 else 4
        n_strips = N // W

        anc_mask = np.zeros((72, H, H), dtype=bool)
        anc_src = np.zeros((72, H, H), dtype=np.int64)
        rr, cc = np.meshgrid(np.arange(H), np.arange(H), indexing="ij")
        for j in range(72):
            turn, step = divmod(j, 9)
            dy, dx = divmod(step, 3)
            r1 = rr.copy()
            c1 = (H - 1 - cc) if turn >= 4 else cc.copy()
            r2, c2 = r1, c1
            for _ in range(turn % 4):
                r2, c2 = H - 1 - c2, r2
            ra_m = r2 + dy - 1
            ca_m = c2 + dx - 1
            for r in range(H):
                for c in range(H):
                    ra = int(ra_m[r, c])
                    ca = int(ca_m[r, c])
                    if 0 <= ra < H and 0 <= ca < H:
                        anc_mask[j, ra, ca] = True
                        anc_src[j, ra, ca] = r * H + c

        q0_a = np.clip((1.0 - amb) * A + amb * blank_a[None, :], 1e-12, 1.0)
        q0_r = np.zeros((3, K, M), dtype=np.float64)
        for m in range(3):
            Rm = assay.unit(R[:, measured[m]])
            q0_r[m] = np.clip((1.0 - amb) * Rm + amb * blank_r[m][None, :], 1e-12, 1.0)

        # Batch-level EM feature efficiencies
        gb_a = np.ones(P, dtype=np.float64)
        for _ in range(3):
            qa_b = assay.unit(q0_a * gb_a[None, :])
            ll_a = np.einsum("nhwp,kp->nhwk", atac, np.log(np.clip(qa_b, 1e-12, 1.0)))
            pa = np.exp(ll_a - logsumexp(ll_a, axis=-1, keepdims=True))
            exp_a = np.einsum("nhw,nhwk,kp->p", atac.sum(-1), pa, qa_b)
            gb_a *= ((atac.sum((0, 1, 2)) + 8.0) / (exp_a + 8.0)) ** 0.85
        qa_b = assay.unit(q0_a * gb_a[None, :])
        ll_a = np.einsum("nhwp,kp->nhwk", atac, np.log(np.clip(qa_b, 1e-12, 1.0)))
        pa_flat = np.exp(ll_a - logsumexp(ll_a, axis=-1, keepdims=True)).reshape(N, H * H, K)

        ll_r_nat = np.zeros((N, 3, H, H, K), dtype=np.float64)
        for m in range(3):
            gb_r = np.ones(M, dtype=np.float64)
            for _ in range(3):
                qr_b = assay.unit(q0_r[m] * gb_r[None, :])
                lr = np.einsum("nhwm,km->nhwk", rna[:, m], np.log(np.clip(qr_b, 1e-12, 1.0)))
                pr = np.exp(lr - logsumexp(lr, axis=-1, keepdims=True))
                exp_r = np.einsum("nhw,nhwk,km->m", rna[:, m].sum(-1), pr, qr_b)
                gb_r *= ((rna[:, m].sum((0, 1, 2)) + 8.0) / (exp_r + 8.0)) ** 0.85
            qr_b = assay.unit(q0_r[m] * gb_r[None, :])
            ll_r_nat[:, m] = np.einsum("nhwm,km->nhwk", rna[:, m], np.log(np.clip(qr_b, 1e-12, 1.0)))
        pr_nat = np.exp(ll_r_nat - logsumexp(ll_r_nat, axis=-1, keepdims=True))

        da_raw = np.log1p(atac.sum(-1))
        da_z = (da_raw - da_raw.mean((1, 2), keepdims=True)) / (da_raw.std((1, 2), keepdims=True) + 0.25)
        dr_raw = np.log1p(rna.sum(-1))
        dr_z = (dr_raw - dr_raw.mean((2, 3), keepdims=True)) / (dr_raw.std((2, 3), keepdims=True) + 0.25)

        anc_src_flat = anc_src.reshape(72, H * H)
        anc_mask_flat = anc_mask.reshape(72, H * H).astype(np.float64)

        # Independent per-round ATAC-RNA registration + Hungarian (no cross-round RNA-RNA / out-of-anchor coupling)
        pose = np.zeros((N, 3), dtype=np.int64)
        for s in range(n_strips):
            pa_s = pa_flat[s * W:(s + 1) * W]
            da_s = da_z[s * W:(s + 1) * W].reshape(W, H * H)
            for m in range(3):
                pr_s = pr_nat[s * W:(s + 1) * W, m].reshape(W, H * H, K)
                dr_s = dr_z[s * W:(s + 1) * W, m].reshape(W, H * H)
                dot = np.einsum("auk,bjuk->abju", pa_s, pr_s[:, anc_src_flat, :])
                sc = np.einsum("abju,ju->abj", np.log(np.clip(K * dot, 1e-12, None)), anc_mask_flat)
                sc += 0.45 * np.einsum("au,bju,ju->abj", da_s, dr_s[:, anc_src_flat], anc_mask_flat)
                bj = np.argmax(sc, axis=-1)
                bsc = np.max(sc, axis=-1)
                ri, ci = linear_sum_assignment(-bsc)
                for a, b in zip(ri, ci):
                    pose[s * W + a, m] = 72 * ((int(b) - int(a)) % W) + int(bj[a, b])

        # Fuse ATAC + registered RNA + isotropic Potts LBP + Bethe pairwise edges (still no field-gain EM or cross-round!)
        ll_tot = ll_a.copy()
        for i in range(N):
            s = i // W
            for m in range(3):
                d, j = divmod(int(pose[i, m]), 72)
                r = s * W + ((i % W + d) % W)
                ll_tot[i] += ll_r_nat[r, m].reshape(H * H, K)[anc_src[j]] * anc_mask[j, :, :, None]

        J = 0.85
        def pass_msg(cav):
            a = logsumexp(cav, axis=-1, keepdims=True)
            b = cav + np.log(np.expm1(J))
            mx = np.maximum(a, b)
            out = mx + np.log(np.exp(a - mx) + np.exp(b - mx))
            return out - logsumexp(out, axis=-1, keepdims=True)

        mu = np.zeros_like(ll_tot); md = np.zeros_like(ll_tot)
        ml = np.zeros_like(ll_tot); mr = np.zeros_like(ll_tot)
        for _ in range(8):
            mu[:, 1:] = 0.5 * mu[:, 1:] + 0.5 * pass_msg(ll_tot[:, :-1] + mu[:, :-1] + ml[:, :-1] + mr[:, :-1])
            md[:, :-1] = 0.5 * md[:, :-1] + 0.5 * pass_msg(ll_tot[:, 1:] + md[:, 1:] + ml[:, 1:] + mr[:, 1:])
            ml[:, :, 1:] = 0.5 * ml[:, :, 1:] + 0.5 * pass_msg(ll_tot[:, :, :-1] + mu[:, :, :-1] + md[:, :, :-1] + ml[:, :, :-1])
            mr[:, :, :-1] = 0.5 * mr[:, :, :-1] + 0.5 * pass_msg(ll_tot[:, :, 1:] + mu[:, :, 1:] + md[:, :, 1:] + mr[:, :, 1:])

        bel = ll_tot + mu + md + ml + mr
        p = np.exp(bel - logsumexp(bel, axis=-1, keepdims=True))
        p = np.clip(p, 0.0, 1.0)
        p /= p.sum(axis=-1, keepdims=True)

        e = np.zeros((N, H, H, 2), dtype=np.float64)
        lu = ll_tot[:, :-1] + mu[:, :-1] + ml[:, :-1] + mr[:, :-1]
        ld = ll_tot[:, 1:] + md[:, 1:] + ml[:, 1:] + mr[:, 1:]
        pu = np.exp(lu - logsumexp(lu, axis=-1, keepdims=True))
        pd = np.exp(ld - logsumexp(ld, axis=-1, keepdims=True))
        sv = np.sum(pu * pd, axis=-1) * np.exp(J)
        dv = 1.0 - np.sum(pu * pd, axis=-1)
        e[:, :-1, :, 0] = np.clip(dv / (sv + dv), 0.0, 1.0)

        ll1 = ll_tot[:, :, :-1] + mu[:, :, :-1] + md[:, :, :-1] + ml[:, :, :-1]
        ll2 = ll_tot[:, :, 1:] + mu[:, :, 1:] + md[:, :, 1:] + mr[:, :, 1:]
        p1 = np.exp(ll1 - logsumexp(ll1, axis=-1, keepdims=True))
        p2 = np.exp(ll2 - logsumexp(ll2, axis=-1, keepdims=True))
        sh = np.sum(p1 * p2, axis=-1) * np.exp(J)
        dh = 1.0 - np.sum(p1 * p2, axis=-1)
        e[:, :, :-1, 1] = np.clip(dh / (sh + dh), 0.0, 1.0)
        return p, e, pose

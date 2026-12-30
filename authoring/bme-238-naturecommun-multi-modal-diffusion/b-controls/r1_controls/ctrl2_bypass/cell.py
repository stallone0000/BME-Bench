"""Control 2 (standalone bypass): ignores live CrossAttentionBlock_cell projections."""
import torch
from backbone import CrossAttentionBlock_cell


class Cell(CrossAttentionBlock_cell):
    def sparse(self, rna, atac, mask):
        # Hardcoded scalars bypassing live q/k/v/trans projections
        cR, cA, gR, gA = 0.30, 0.30, 0.8, 0.8
        logits_ra = cR * rna.unsqueeze(-1) * atac.unsqueeze(-2)
        logits_ar = cA * atac.unsqueeze(-1) * rna.unsqueeze(-2)
        w0 = mask[0]
        w1t = mask[1].transpose(-1, -2)
        Q_ra = torch.softmax(logits_ra + torch.where(w0 > 0, torch.log(w0.clamp_min(1e-300)), torch.full_like(w0, float("-inf"))), dim=-1)
        Q_ar = torch.softmax(logits_ar + torch.where(w1t > 0, torch.log(w1t.clamp_min(1e-300)), torch.full_like(w1t, float("-inf"))), dim=-1)
        mu_a = (Q_ra * atac.unsqueeze(-2)).sum(dim=-1)
        mu_r = (Q_ar * rna.unsqueeze(-2)).sum(dim=-1)
        var_a = (Q_ra * (atac.unsqueeze(-2) - mu_a.unsqueeze(-1)) ** 2).sum(dim=-1)
        var_r = (Q_ar * (rna.unsqueeze(-2) - mu_r.unsqueeze(-1)) ** 2).sum(dim=-1)
        return rna + gR * mu_a, atac + gA * mu_r, 1.0 + gR * cR * var_a, 1.0 + gA * cA * var_r

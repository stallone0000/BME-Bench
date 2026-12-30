"""Control 3 (decoupled/static top-k): exact sparse execution, static base-path top-k graph."""
import math
import torch
from backbone import CrossAttentionBlock_cell


class Cell(CrossAttentionBlock_cell):
    def sparse(self, rna, atac, mask):
        cR = torch.dot(self.q_rna.weight.reshape(-1), self.k_atac.weight.reshape(-1)) / 8.0
        cA = torch.dot(self.q_atac.weight.reshape(-1), self.k_rna.weight.reshape(-1)) / 8.0
        gR = torch.dot(self.trans_rna.weight.reshape(-1), self.v_atac.weight.reshape(-1))
        gA = torch.dot(self.trans_atac.weight.reshape(-1), self.v_rna.weight.reshape(-1))

        logits_ra = cR * rna.unsqueeze(-1) * atac.unsqueeze(-2)
        logits_ar = cA * atac.unsqueeze(-1) * rna.unsqueeze(-2)
        w0 = mask[0]
        w1t = mask[1].transpose(-1, -2)
        neg_inf = float("-inf")
        log_w0 = torch.where(w0 > 0, torch.log(w0.clamp_min(1e-300)), torch.full_like(w0, neg_inf))
        log_w1t = torch.where(w1t > 0, torch.log(w1t.clamp_min(1e-300)), torch.full_like(w1t, neg_inf))

        Q_ra = torch.softmax(logits_ra + log_w0, dim=-1)
        Q_ar = torch.softmax(logits_ar + log_w1t, dim=-1)

        mu_a = torch.matmul(Q_ra, atac.unsqueeze(-1)).squeeze(-1)
        mu_r = torch.matmul(Q_ar, rna.unsqueeze(-1)).squeeze(-1)
        var_a = (Q_ra * (atac.unsqueeze(-2) - mu_a.unsqueeze(-1)) ** 2).sum(dim=-1)
        var_r = (Q_ar * (rna.unsqueeze(-2) - mu_r.unsqueeze(-1)) ** 2).sum(dim=-1)

        R = rna + gR * mu_a
        A = atac + gA * mu_r
        DR = 1.0 + (gR * cR) * var_a
        DA = 1.0 + (gA * cA) * var_r
        return R, A, DR, DA

"""Exact sparse execution + analytical diagonal Jacobian for controls 3-5."""
import torch
import torch.nn.functional as F
from backbone import CrossAttentionBlock_cell


class Cell(CrossAttentionBlock_cell):
    def sparse(self, rna, atac, mask):
        _, _, _, _, p_r_dense, p_a_dense = self._forward(rna.unsqueeze(1), atac.unsqueeze(1))
        w0 = mask[0]
        w1_t = mask[1].transpose(0, 1)

        pr = p_r_dense * w0.unsqueeze(0)
        pr = pr / pr.sum(dim=-1, keepdim=True)
        pa = p_a_dense * w1_t.unsqueeze(0)
        pa = pa / pa.sum(dim=-1, keepdim=True)

        v_atac = self.v_atac(atac.unsqueeze(-1))
        v_rna = self.v_rna(rna.unsqueeze(-1))
        R = rna + self.trans_rna(torch.matmul(pr, v_atac)).squeeze(-1)
        A = atac + self.trans_atac(torch.matmul(pa, v_rna)).squeeze(-1)

        cR = torch.dot(self.q_rna.weight.reshape(-1), self.k_atac.weight.reshape(-1)) / 8.0
        cA = torch.dot(self.q_atac.weight.reshape(-1), self.k_rna.weight.reshape(-1)) / 8.0
        sR = torch.dot(self.trans_rna.weight.reshape(-1), self.v_atac.weight.reshape(-1))
        sA = torch.dot(self.trans_atac.weight.reshape(-1), self.v_rna.weight.reshape(-1))

        mu_y = (pr * atac.unsqueeze(1)).sum(dim=-1)
        var_y = (pr * (atac.unsqueeze(1) - mu_y.unsqueeze(-1)) ** 2).sum(dim=-1)
        mu_x = (pa * rna.unsqueeze(1)).sum(dim=-1)
        var_x = (pa * (rna.unsqueeze(1) - mu_x.unsqueeze(-1)) ** 2).sum(dim=-1)

        DR = 1.0 + (sR * cR) * var_y
        DA = 1.0 + (sA * cA) * var_x
        return R, A, DR, DA

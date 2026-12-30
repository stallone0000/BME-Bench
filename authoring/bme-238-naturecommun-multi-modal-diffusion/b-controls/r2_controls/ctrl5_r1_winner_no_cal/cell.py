"""Exact Cell.sparse for Control 5 (R1-winner style without calibration)."""
import torch
import torch.nn.functional as F
from backbone import CrossAttentionBlock_cell


class Cell(CrossAttentionBlock_cell):
    def sparse(self, rna, atac, mask):
        cR = torch.dot(self.q_rna.weight.reshape(-1), self.k_atac.weight.reshape(-1)) / 8.0
        cA = torch.dot(self.q_atac.weight.reshape(-1), self.k_rna.weight.reshape(-1)) / 8.0
        gR = torch.dot(self.trans_rna.weight.reshape(-1), self.v_atac.weight.reshape(-1))
        gA = torch.dot(self.trans_atac.weight.reshape(-1), self.v_rna.weight.reshape(-1))

        att_r = F.softmax(cR * rna[:, :, None] * atac[:, None, :], dim=-1)
        wr = att_r * mask[0][None, :, :]
        wr = wr / wr.sum(dim=-1, keepdim=True)
        ea = (wr * atac[:, None, :]).sum(dim=-1)
        ea2 = (wr * (atac[:, None, :] ** 2)).sum(dim=-1)
        R = rna + gR * ea
        DR = 1.0 + gR * cR * (ea2 - ea * ea)

        att_a = F.softmax(cA * atac[:, :, None] * rna[:, None, :], dim=-1)
        wa = att_a * mask[1].transpose(0, 1)[None, :, :]
        wa = wa / wa.sum(dim=-1, keepdim=True)
        er = (wa * rna[:, None, :]).sum(dim=-1)
        er2 = (wa * (rna[:, None, :] ** 2)).sum(dim=-1)
        A = atac + gA * er
        DA = 1.0 + gA * cA * (er2 - er * er)
        return R, A, DR, DA

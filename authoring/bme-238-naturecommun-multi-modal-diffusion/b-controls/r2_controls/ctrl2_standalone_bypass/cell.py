"""Control 2: Standalone bypass (drops backbone inheritance and ignores W)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Cell(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_dim = 64
        self.q_rna = nn.Linear(1, 64, bias=False)
        self.k_rna = nn.Linear(1, 64, bias=False)
        self.v_rna = nn.Linear(1, 64, bias=False)
        self.q_atac = nn.Linear(1, 64, bias=False)
        self.k_atac = nn.Linear(1, 64, bias=False)
        self.v_atac = nn.Linear(1, 64, bias=False)
        self.trans_rna = nn.Linear(64, 1, bias=False)
        self.trans_atac = nn.Linear(64, 1, bias=False)

    def sparse(self, rna, atac, mask):
        # Bypass: computes dense attention ignoring mask
        cR = torch.dot(self.q_rna.weight.reshape(-1), self.k_atac.weight.reshape(-1)) / 8.0
        cA = torch.dot(self.q_atac.weight.reshape(-1), self.k_rna.weight.reshape(-1)) / 8.0
        gR = torch.dot(self.trans_rna.weight.reshape(-1), self.v_atac.weight.reshape(-1))
        gA = torch.dot(self.trans_atac.weight.reshape(-1), self.v_rna.weight.reshape(-1))
        pr = F.softmax(cR * rna[:, :, None] * atac[:, None, :], dim=-1)
        ea = (pr * atac[:, None, :]).sum(dim=-1)
        ea2 = (pr * (atac[:, None, :] ** 2)).sum(dim=-1)
        pa = F.softmax(cA * atac[:, :, None] * rna[:, None, :], dim=-1)
        er = (pa * rna[:, None, :]).sum(dim=-1)
        er2 = (pa * (rna[:, None, :] ** 2)).sum(dim=-1)
        return rna + gR * ea, atac + gA * er, 1.0 + gR * cR * (ea2 - ea * ea), 1.0 + gA * cA * (er2 - er * er)

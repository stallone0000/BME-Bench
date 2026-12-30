# SPDX-License-Identifier: GPL-3.0-only
"""Frozen engineering readout for reference-channel qualification."""
from types import SimpleNamespace
import torch
from torch import nn
from experts import InputEmbedding, RMSNorm, SparseExpertsLayer


class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = SimpleNamespace(input_size=6, hidden_size=8, intermediate_size=8,
                              hidden_act='silu', num_experts=4, num_experts_per_tok=1)
        self.embedding = InputEmbedding(cfg)
        self.norm = RMSNorm(8)
        self.ffn_layer = SparseExpertsLayer(cfg)
        with torch.no_grad():
            self.embedding.emb_layer.weight.copy_(torch.tensor([
                [0,1,0,0,0,0],[0,0,0,1,0,0],[0,0,0,0,1,0],
                [1,0,0,0,0,0],[0,0,1,0,0,0],[0,0,0,0,0,1],
                [0,1,0,1,0,0],[0,0,0,0,0,1.]]))
            self.embedding.gate_layer.weight.zero_()
            self.embedding.gate_layer.weight[:,5] = 1.28
            self.ffn_layer.gate.weight.zero_()
            self.ffn_layer.gate.weight[:, :3] = torch.tensor(
                [[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,.6]])
            self.ffn_layer.gate.weight[0,5] = .55
            self.ffn_layer.shared_expert_gate.weight.fill_(.12)
            for j, block in enumerate([*self.ffn_layer.experts, self.ffn_layer.shared_expert]):
                block.gate_proj.weight.copy_(torch.eye(8))
                block.up_proj.weight.copy_(torch.eye(8))
                block.down_proj.weight.copy_(torch.eye(8)*.08)
                if j:
                    block.down_proj.weight[6, j-1] += .24

    def forward(self, x):
        m, s, a, b, f = x.unbind(-1)
        z = torch.stack(((m-1)*20, s*25, a/60, b/6, f/2, torch.ones_like(f)), -1)
        h = self.embedding(z)
        delta, _ = self.ffn_layer(self.norm(h))
        return h + delta


class Spectrum(nn.Module):
    def forward(self, img):
        p = 10**(img / 10)
        bands = [p[..., i:j, :].sum(-2).mean(-1).sqrt()
                 for i,j in [(1,3),(3,9),(9,17),(17,33)]]
        low, mid, high, tail = [v*36 for v in bands]
        return torch.stack((mid, low, high, tail, low*0, mid*0,
                            low+mid+high, low*0), -1)


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Temporal()
        self.img_encoder = Spectrum()
        self.norm1 = nn.Identity()
        self.norm2 = nn.Identity()
        self.cross_attn = nn.MultiheadAttention(8, num_heads=2)
        self.classifiers = nn.ModuleList([
            nn.Sequential(nn.Linear(8, 2), nn.ReLU(), nn.Linear(2, 1), nn.Sigmoid())
            for _ in range(4)
        ])
        with torch.no_grad():
            self.cross_attn.in_proj_weight.copy_(torch.eye(8).repeat(3,1))
            self.cross_attn.in_proj_weight[:16] *= .25
            self.cross_attn.out_proj.weight.copy_(torch.eye(8))
            for cls, center in zip(self.classifiers, (.18, .95, 1.85, 3.1)):
                cls[0].weight[0] = torch.tensor([.23,.23,.04,.02,.01,0,.31,0])
                cls[0].weight[1] = -cls[0].weight[0]
                cls[0].bias.copy_(torch.tensor([-center,center]))
                cls[2].weight.fill_(-4)
                cls[2].bias.fill_(1.8)
        self.requires_grad_(False)
        self.eval()

    def forward(self, x, img):
        processed = self.norm1(self.encoder(x))
        img_features = self.norm2(self.img_encoder(img))
        combined = processed + img_features
        # Context includes every acquired window in this shift.
        combined = combined.reshape(-1, 1, 8)
        context, _ = self.cross_attn(combined, combined, combined)
        combined = (.65 * combined + .35 * context).reshape_as(processed)
        outputs = [cls(combined) for cls in self.classifiers]
        return torch.cat(outputs, dim=-1)

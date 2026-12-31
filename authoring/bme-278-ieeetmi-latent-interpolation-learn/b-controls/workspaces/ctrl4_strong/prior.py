"""Frozen midpoint noise predictor. Inputs and decoded outputs in magnitude units."""
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from sampler import make_beta_schedule
from pathlib import Path

BETAS = make_beta_schedule(100, 'linear', linear_end=.12)

class Codec(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('basis', torch.tensor([
            [1,1,1,1], [1,1,-1,-1], [1,-1,1,-1]
        ]).float().reshape(3,1,2,2)*.5)

    def encode_stage_2_inputs(self, x):
        return F.conv2d((x-.25)*2, self.basis, stride=2)

    def decode_stage_2_outputs(self, z):
        return F.conv_transpose2d(z, self.basis, stride=2)*.5+.25

class Score(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Conv2d(8,24,3,padding=1), nn.SiLU(),
                                     nn.Conv2d(24,24,3,padding=1), nn.SiLU())
        self.merge = nn.Sequential(nn.Conv2d(28,24,3,padding=1), nn.SiLU(),
                                   nn.Conv2d(24,24,3,padding=1), nn.SiLU(),
                                   nn.Conv2d(24,3,3,padding=1))
        self.codec = Codec()
        self.register_buffer('alpha', torch.tensor(np.cumprod(1-BETAS)).float())

    def forward(self, z, t, cond):
        pair = cond['c_img']
        f = self.context(F.pixel_unshuffle((pair-.25)*4,2))
        a = self.alpha[t,None,None,None]
        m = self.merge(torch.cat([f,z,a.expand_as(z[:,:1])],1))
        clean = self.codec.encode_stage_2_inputs(pair.mean(1,keepdim=True)) + m
        return (z-a.sqrt()*clean)/(1-a).sqrt()

def frozen():
    net = Score()
    bank = np.fromfile(Path(__file__).with_name("filters.bin"), dtype="<f4")
    offset = 0
    for tensor in net.state_dict().values():
        count = tensor.numel()
        tensor.copy_(torch.from_numpy(bank[offset:offset+count]).reshape(tensor.shape))
        offset += count
    assert offset == len(bank)
    return net.requires_grad_(False).eval()

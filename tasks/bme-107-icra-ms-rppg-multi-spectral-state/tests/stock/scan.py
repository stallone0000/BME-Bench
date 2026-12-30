"""CPU inference for the real-valued two-direction sequence layer."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class Sequence(nn.Module):
    def __init__(self, d_model, d_state, d_conv, expand):
        super().__init__()
        width = d_model * expand
        self.rank = math.ceil(d_model / 16)
        self.order = d_state
        self.in_proj = nn.Linear(d_model, 2 * width, bias=False)
        self.out_proj = nn.Linear(width, d_model, bias=False)
        for s in ('', '_b'):
            setattr(self, 'A' + s + '_log', nn.Parameter(torch.zeros(width, d_state)))
            setattr(self, 'D' + s, nn.Parameter(torch.ones(width)))
            setattr(self, 'conv1d' + s, nn.Conv1d(width, width, d_conv,
                    groups=width, padding=d_conv - 1))
            setattr(self, 'x_proj' + s, nn.Linear(width, self.rank + 2*d_state, bias=False))
            setattr(self, 'dt_proj' + s, nn.Linear(self.rank, width))

    def sweep(self, tokens, suffix):
        x, gate = tokens.chunk(2, dim=-1)
        v = getattr(self, 'conv1d' + suffix)(x.transpose(1, 2))
        v = F.silu(v[..., :x.size(1)].transpose(1, 2))
        factors = getattr(self, 'x_proj' + suffix)(v)
        time, write, read = factors.split([self.rank, self.order, self.order], dim=-1)
        step = F.softplus(getattr(self, 'dt_proj' + suffix)(time))
        decay = -getattr(self, 'A' + suffix + '_log').exp()
        residual = getattr(self, 'D' + suffix)
        transition = (step.transpose(0, 1).unsqueeze(-1) * decay).exp()
        drive = (v * step).unsqueeze(-1) * write.unsqueeze(-2)
        memory = torch.zeros_like(drive[:, 0])
        terms = []
        for gain, injection, coeff in zip(transition, drive.unbind(1), read.unbind(1)):
            memory = memory * gain + injection
            terms.append((memory * coeff[:, None]).sum(-1))
        return (torch.stack(terms, 1) + v * residual) * F.silu(gate)

    def forward(self, x):
        tokens = self.in_proj(x)
        return self.out_proj(self.sweep(tokens, '') + self.sweep(tokens.flip(1), '_b').flip(1))

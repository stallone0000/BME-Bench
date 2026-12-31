"""Factory drive electronics, material channels and optical geometry."""
import math
import torch
from .rnn_cell import NormedGruCell


def routing():
    # Row vectors of paired section deflections -> tendon excursions
    return torch.kron(torch.eye(3), torch.tensor([
        [1., -.5, -.5], [0., math.sqrt(.75), -math.sqrt(.75)]]))


def pose(q):
    """Return xyz and flattened rotation matrix from paired arc deflections."""
    p = q.new_zeros((*q.shape[:-1], 3))
    R = torch.eye(3, dtype=q.dtype)
    for pair in q.split(2, -1):
        xy = pair / 18.
        a = torch.linalg.vector_norm(xy, dim=-1, keepdim=True)
        s = torch.sinc(a / math.pi)
        c = .5 * torch.sinc(a / (2 * math.pi)).square()
        step = 256 * torch.cat([xy * c, s], -1)
        p = p + (R @ step.unsqueeze(-1)).squeeze(-1)
        x, y = xy.unbind(-1)
        z = torch.zeros_like(x)
        K = torch.stack([z, z, x, z, z, y, -x, -y, z], -1).unflatten(-1, (3, 3))
        R = R @ (torch.eye(3, dtype=q.dtype) + s[..., None]*K + c[..., None]*(K@K))
    return torch.cat([p, R.flatten(-2)], -1)


class Drive(NormedGruCell):
    """Fixed factory channels. Three memory bands per cable."""
    def __init__(self):
        super().__init__(18, 27, ln=False)
        with torch.no_grad():
            for p in self.parameters():
                p.zero_()
            self.x_net.bias[:27] = torch.logit(
                torch.tensor([.48, .87, .962]).repeat_interleave(9))
            self.x_net.weight[54:63, 9:] = torch.eye(9) / 2.2
            self.x_net.weight[63:72, 9:] = torch.eye(9) / 1.1
            self.x_net.weight[72:, :9] = torch.eye(9) / 2.5
            self.h_net.weight[63:72, 9:18] = torch.eye(9) * 1.35
        self.requires_grad_(False)

    def advance(self, lv, u, h):
        l, v = lv.chunk(2, -1)
        v = .59*v + .41*u
        lv = torch.cat([l + .02*v, v], -1)
        return lv, self(lv, h)

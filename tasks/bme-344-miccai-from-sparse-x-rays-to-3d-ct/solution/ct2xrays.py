"""Differentiable parallel acquisition port."""
import torch


def get_residual(estimate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    return estimate - reference


class Detector:
    def __init__(self, angles):
        y, x = torch.meshgrid(*([torch.arange(24)-11.5]*2), indexing='ij')
        p = 19.5 + angles.cos()[:,None]*x.flatten() + angles.sin()[:,None]*y.flatten()
        self.matrix = (1-(torch.arange(40)[:,None]-p[:,None]).abs()).relu().reshape(-1,576)

    def get_xrays_from_ct(self, volume, offsets):
        proj = (self.matrix @ volume.reshape(24,-1).T).view(-1,40,24).transpose(1,2)
        idx = torch.arange(40) - offsets[:,:,None]
        base = idx.floor().long()
        w = idx-base
        def at(t):
            return proj.gather(2,t.clamp(0,39)) * ((t>=0) & (t<40))
        return at(base)*(1-w)+at(base+1)*w

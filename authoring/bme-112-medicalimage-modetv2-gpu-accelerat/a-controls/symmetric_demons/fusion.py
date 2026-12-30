import torch
import torch.nn as nn
import torch.nn.functional as F
from operators import SpatialTransformer


def smooth(x, count=1):
    for _ in range(count):
        x = F.avg_pool3d(x,3,1,1,count_include_pad=False)
    return x


class RegHead(nn.Module):
    """Symmetric multiscale patch matching and stabilized demons refinement."""
    def __init__(self, in_channels, channels):
        super().__init__()

    def forward(self, modes, fixed, warped, flow, spacing, factor, step):
        if step == 0:
            self.pull = SpatialTransformer(fixed.shape[2:]).to(flow.device)
        def reverse(u):
            return self.pull(u.flip(0),flow)
        consistency = flow + reverse(flow)
        if step == 4:
            return -.48*consistency
        # Local additive shading correction, symmetric force, robust denominator.
        r = fixed-warped
        r = r - .75*smooth(r,4)
        grad = torch.cat(torch.gradient((fixed+warped)*.5,dim=(2,3,4)),1)
        pitch = grad.new_tensor(spacing).view(1,3,1,1,1)
        scale = (pitch.mean()/pitch).square()
        force = r*grad*scale/((grad.square()*scale).sum(1,True)+r.square()+.0004)
        raw, contrast = modes.chunk(2,1)
        votes = .62*raw+.38*contrast
        tissue = ((fixed+warped)*2.5).clamp(0,1)
        if step == 0 and factor == 4:
            mu = (votes*tissue).sum((2,3,4),True)/tissue.sum((2,3,4),True).clamp_min(1)
            return .85*(mu-mu.flip(0)) + .4*smooth(votes*tissue,2)
        # Pool support for low-texture regions.
        patch = smooth(votes*tissue,2)/smooth(tissue,2).clamp_min(.2)
        mix = {4:.50,2:.20,1:.10}[factor]
        local = mix*patch + (1-mix)*smooth(force,2)
        update = (local-reverse(local))*.5
        elastic = smooth(flow)-flow
        return 1.85*update + .22*elastic - .47*consistency

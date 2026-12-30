import torch
import torch.nn as nn
import torch.nn.functional as F
from operators import SpatialTransformer


def smooth(x, count=1):
    for _ in range(count):
        x = F.avg_pool3d(x,3,1,1,count_include_pad=False)
    return x


class RegHead(nn.Module):
    """Symmetric multiscale patch matching and local least squares refinement."""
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
        # Regularized patch normal equations in scaled coordinates.
        r = fixed-warped
        r = r - .55*smooth(r,5)
        grad = torch.cat(torch.gradient((fixed+warped)*.5,dim=(2,3,4)),1)
        pitch = grad.new_tensor(spacing).view(1,3,1,1,1)
        scale = pitch.mean()/pitch
        grad = grad*scale
        moment = (grad[:,:,None]*grad[:,None]).flatten(1,2)
        terms = smooth(torch.cat((moment,grad*r),1), 2 if factor>1 else 3)
        lhs = terms[:,:9].movedim(1,-1).reshape(*r.shape[:1],*r.shape[2:],3,3)
        rhs = terms[:,9:].movedim(1,-1).unsqueeze(-1)
        reg = .0005*factor*torch.eye(3,device=grad.device)
        # Tiny SPD systems with a fixed number of conjugate-gradient steps.
        lhs = lhs + reg
        sol = torch.zeros_like(rhs)
        residual = rhs
        direction = residual
        def dot(a,b):
            return (a*b).sum(-2,keepdim=True)
        for i in range(3):
            prod = lhs @ direction
            alpha = dot(residual,residual)/dot(direction,prod).clamp_min(1e-20)
            sol = sol + alpha*direction
            nxt = residual - alpha*prod
            beta = dot(nxt,nxt)/dot(residual,residual).clamp_min(1e-20)
            direction = nxt + beta*direction
            residual = nxt
        force = scale*sol.squeeze(-1).movedim(-1,1)
        raw, contrast = modes.chunk(2,1)
        votes = .62*raw+.38*contrast
        tissue = ((fixed+warped)*2.5).clamp(0,1)
        if step == 0 and factor == 4:
            mu = (votes*tissue).sum((2,3,4),True)/tissue.sum((2,3,4),True).clamp_min(1)
            # One-dimensional search for an initial global translation.
            direction = (mu-mu.flip(0))/2
            trials = torch.arange(0,6.1,.25,device=flow.device)
            samples = direction[None]*trials[:,None,None,None,None,None]
            samples = samples.expand(-1,*flow.shape)
            images = self.pull(warped.repeat(len(trials),1,1,1,1),
                               samples.flatten(0,1)).view(len(trials),*fixed.shape)
            costs = (images-fixed).abs().mean((1,2,3,4,5))
            return samples[costs.argmin()] + .2*smooth(votes*tissue,2)
        # Pool support for low-texture regions.
        patch = smooth(votes*tissue,2)/smooth(tissue,2).clamp_min(.2)
        mix = {4:.35,2:.15,1:.075}[factor]
        local = mix*patch + (1-mix)*smooth(force)
        update = (local-reverse(local))*.5
        elastic = smooth(flow)-flow
        return 1.35*update + .22*elastic - .47*consistency

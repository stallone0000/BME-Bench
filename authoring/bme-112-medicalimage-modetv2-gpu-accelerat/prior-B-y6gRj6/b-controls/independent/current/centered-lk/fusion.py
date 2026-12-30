"""Centered local affine photometric regression with a two-mode motion prior."""
import torch
from torch import nn
from torch.nn.functional import avg_pool3d
from operators import SpatialTransformer

def blur(a):
    return avg_pool3d(a,3,1,1,count_include_pad=False)

def window(a):
    return blur(blur(blur(blur(a))))

class RegHead(nn.Module):
    def __init__(self,in_channels,channels):
        super().__init__()

    def forward(self,modes,fixed,warped,flow,spacing,factor,step):
        warp = SpatialTransformer(flow.shape[2:]).to(flow.device)
        mid = (fixed+warped)*.5
        predictors = torch.cat((*torch.gradient(mid,dim=(2,3,4)),mid),dim=1)
        residual = fixed-warped
        # Eliminate a free intercept from the local normal equations.
        mu = window(predictors)
        products = (predictors[:,:,None]*predictors[:,None]).flatten(1,2)
        cov = window(products).unflatten(1,(4,4))-mu[:,:,None]*mu[:,None]
        rhs = window(predictors*residual)-mu*window(residual)
        prior = blur(modes.view(2,2,3,*flow.shape[2:]).mean(1))
        lam = .00018*factor
        penalty = flow.new_tensor([lam]*3+[.0008]).diag()
        rhs = rhs+torch.cat([lam*prior,torch.zeros_like(mid)],1)
        sol = torch.linalg.solve(cov.movedim((1,2),(-2,-1))+penalty,rhs.movedim(1,-1).unsqueeze(-1))
        v = window(sol[...,0].movedim(-1,1)[:,:3].clamp(-1,1))
        sym = (v-warp(v.flip(0),flow))*.5
        cycle = flow+warp(flow.flip(0),flow)
        return (.8,.75,.6,.25,.075)[step]*sym-.49*cycle+.28*(blur(flow)-flow)

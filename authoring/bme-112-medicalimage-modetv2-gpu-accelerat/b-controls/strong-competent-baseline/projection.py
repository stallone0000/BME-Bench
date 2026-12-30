import torch
from torch import nn
import torch.nn.functional as F

class ProjectionLayer(nn.Module):
    def __init__(self,in_channels,dim=6,norm=nn.LayerNorm):
        super().__init__()
    def forward(self,fixed,warped,flow,spacing,factor,step):
        v = torch.cat((fixed,warped))
        patches = []
        for r in [1,2]:
            samples = [v]
            for axis in (2,3,4):
                ix = torch.arange(v.size(axis),device=v.device)
                samples.extend(v.index_select(axis,(ix+j).clamp(0,len(ix)-1)) for j in (-r,r))
            stack = torch.cat(samples,1)
            patch = F.normalize(stack-stack.mean(1,True),dim=1,eps=.07)
            patches.append(torch.cat([patch,patch,torch.ones_like(v)*.5,v],1))
        q,k = (4*torch.cat(patches,1).movedim(1,-1)).chunk(2)
        i = torch.arange(-1,2,device=v.device).float()
        penalty = sum(t*t for t in torch.meshgrid(i,i,i,indexing='ij'))
        return q,k,torch.stack([-.6*penalty,-1.3*penalty])

import torch
from torch import nn
import torch.nn.functional as F
from operators import SpatialTransformer

def smooth(t,n):
    for _ in range(n):
        t=F.avg_pool3d(t,3,1,1,count_include_pad=False)
    return t

class RegHead(nn.Module):
    def __init__(self,in_channels,channels):
        super().__init__()

    def forward(self,modes,fixed,warped,flow,spacing,factor,step):
        pull=SpatialTransformer(flow.shape[2:]).to(flow.device)
        diff=fixed-warped
        grad=torch.cat(torch.gradient((fixed+warped)/2,dim=(2,3,4)),1)
        if factor==1:
            diff=diff-.75*smooth(diff,6)
            grad=grad-.75*smooth(grad,6)
        # Damped local Lucas-Kanade normal equations with patch prior
        weight=(1+(diff/.12).square()).rsqrt()
        prior=.5*(modes[:,:3]+modes[:,3:])
        A=smooth((grad[:,None]*grad[:,:,None]*weight[:,None]).flatten(1,2),3)
        A=A.unflatten(1,(3,3)).movedim((1,2),(-2,-1))
        reg=.00015 if factor==1 else .00045
        rhs=smooth(grad*diff*weight,3)+reg*smooth(prior,2)
        update=torch.linalg.solve(A+reg*torch.eye(3,device=A.device),rhs.movedim(1,-1)[...,None]).squeeze(-1).movedim(-1,1)
        update=smooth(update.clamp(-.85,.85),2)
        sym=.5*(update-pull(update.flip(0),flow))
        cycle=flow+pull(flow.flip(0),flow)
        gain=.8 if step<3 else .36 if step==3 else .09
        return gain*sym+.17*(smooth(flow,2)-flow)-.49*cycle

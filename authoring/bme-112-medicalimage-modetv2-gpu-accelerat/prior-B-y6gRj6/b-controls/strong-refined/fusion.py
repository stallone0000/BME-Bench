import torch
import torch.nn.functional as F
from torch import nn
from operators import SpatialTransformer

def smooth(v,n):
    for _ in range(n):
        v=F.avg_pool3d(v,3,1,1,count_include_pad=False)
    return v

class RegHead(nn.Module):
    def __init__(self,in_channels,channels):
        super().__init__()
    def forward(self,modes,fixed,warped,flow,spacing,factor,step):
        pull=SpatialTransformer(flow.shape[2:]).to(flow.device)
        # Robust symmetric optical flow force with a local least squares estimate
        grad=torch.cat(torch.gradient((fixed+warped)*.5,dim=(2,3,4)),1)
        diff=fixed-warped
        diff=diff-.65*smooth(diff,5) if factor==1 else diff
        force=smooth(diff*grad,1)/(smooth(grad.square().sum(1,True)+diff.square(),1)+.0006)
        match=.55*modes[:,:3]+.45*modes[:,3:]
        v=smooth(1.45*force+.32*match,3 if factor==4 else 4)
        v=.5*(v-pull(v.flip(0),flow))
        consistency=flow+pull(flow.flip(0),flow)
        update=v*(.24 if step==4 else 1.)-.47*consistency
        return update+.15*(smooth(flow,1)-flow)

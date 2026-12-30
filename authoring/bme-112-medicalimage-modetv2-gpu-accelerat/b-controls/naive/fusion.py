from torch import nn
import torch.nn.functional as F
class RegHead(nn.Module):
    def __init__(self,in_channels,channels):
        super().__init__()
    def forward(self,modes,fixed,warped,flow,spacing,factor,step):
        return F.avg_pool3d(.4*(modes[:,:3]+modes[:,3:]),3,1,1,count_include_pad=False)

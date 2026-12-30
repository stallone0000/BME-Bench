import torch
import torch.nn.functional as F
from torch import nn
class ProjectionLayer(nn.Module):
    def __init__(self,in_channels,dim=6,norm=nn.LayerNorm):
        super().__init__()
    def forward(self,fixed,warped,flow,spacing,factor,step):
        x=torch.cat([fixed,warped])
        padded=F.pad(x,(1,)*6,mode="replicate")
        d,h,w=x.shape[-3:]
        patches=[]
        for a,b,c in [(0,0,0),(1,0,0),(0,1,0),(0,0,1),(1,1,0),(0,1,1),(1,0,1)]:
            for sign in [-1,1]:
                patches.append(padded[:,:,1+sign*a:1+sign*a+d,1+sign*b:1+sign*b+h,1+sign*c:1+sign*c+w])
        raw=torch.cat(patches,1).movedim(1,-1)
        centered=raw-raw.mean(-1,keepdim=True)
        z=torch.stack([raw*3,centered/(centered.square().mean(-1,keepdim=True)+.008).sqrt()*.86],-2)
        q,k=z.chunk(2,0)
        def encode(v,sign):
            one=torch.ones_like(v[...,:1])
            norm=-v.square().sum(-1,keepdim=True)
            return torch.cat([v*(2**.5),norm+5 if sign else one,one if sign else norm],-1).flatten(-2)
        r=torch.arange(-1,2,device=x.device,dtype=x.dtype)
        d=sum(a*a for a in torch.meshgrid(r,r,r,indexing='ij'))
        return encode(q,True),encode(k,False),(-.86*d).repeat(2,1,1,1)

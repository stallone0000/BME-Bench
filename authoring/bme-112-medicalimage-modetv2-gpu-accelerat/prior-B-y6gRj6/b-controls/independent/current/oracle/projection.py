import torch
import torch.nn as nn
import torch.nn.functional as F
from itertools import product


class ProjectionLayer(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.offsets = [o for o in product((-1,0,1), repeat=3) if sum(map(abs,o)) in (1,3)]

    def forward(self, fixed, warped, flow, spacing, factor, step):
        # Physical appearance and local contrast provide complementary votes.
        x = torch.cat((fixed, warped))
        pad = F.pad(x,(1,)*6,mode='replicate')
        d,h,w = fixed.shape[2:]
        patches = torch.cat([pad[:,:,1+i:1+i+d,1+j:1+j+h,1+k:1+k+w]
                             for i,j,k in self.offsets],1)
        p = patches - patches.mean(1, keepdim=True)
        norm = p / (.025+p.square().sum(1,keepdim=True)).sqrt()
        queries, keys = [], []
        for desc in (torch.cat((patches*3.2, x*8),1), norm*3.1):
            a,b = desc.chunk(2)
            ones = torch.ones_like(a[:,:1])
            q = torch.cat((a,ones),1)
            k = torch.cat((b,14-.5*b.square().sum(1,keepdim=True)),1)
            queries.append(F.pad(q,(0,0,0,0,0,0,0,16-q.shape[1])))
            keys.append(F.pad(k,(0,0,0,0,0,0,0,16-k.shape[1])))
        bias = -torch.stack(torch.meshgrid(*([torch.arange(-1,2,device=x.device)]*3),
                                           indexing='ij')).square().sum(0).float()
        return (torch.cat(queries,1).movedim(1,-1), torch.cat(keys,1).movedim(1,-1),
                torch.stack((bias*.54,bias*.7)))

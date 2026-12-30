import torch
from torch import nn
from operators import SpatialTransformer

class RegHead(nn.Module):
    """Symmetric robust polynomial Lucas-Kanade with photometric nuisance parameters."""
    def __init__(self,in_channels,channels):
        super().__init__()
    def forward(self,modes,fixed,warped,flow,spacing,factor,step):
        shape = flow.shape[2:]
        coords = torch.meshgrid(*(torch.linspace(-1,1,n,device=flow.device) for n in shape),indexing='ij')
        basis = [torch.ones_like(coords[0]),*coords]
        if factor<4:
            basis += [a*b for i,a in enumerate(coords) for b in coords[i:]]
        phi = torch.stack(basis,-1).reshape(-1,len(basis))
        x,y = [t.flatten(2).transpose(1,2) for t in (fixed,warped)]
        gain = x.std(1,keepdim=True)/y.std(1,keepdim=True).clamp_min(.01)
        residual = (x-x.mean(1,True))-gain*(y-y.mean(1,True))
        midpoint = (fixed+gain.view(2,1,1,1,1)*warped)*.5
        g = torch.cat(torch.gradient(midpoint,dim=(2,3,4)),1).flatten(2).transpose(1,2)
        H = (g.unsqueeze(-1)*phi[:,None,:]).flatten(2)
        H = torch.cat([H,torch.ones_like(y),y,y.square()],2)
        w = (1+(residual/(.05*factor))**2).rsqrt()
        htw = (H*w).transpose(1,2)
        damping = .000003*len(phi)*torch.eye(H.size(2),device=flow.device)
        coef = torch.linalg.solve(htw@H+damping,htw@residual)
        field = (coef[:,:-3].reshape(2,3,-1)@phi.T).reshape_as(flow)
        match = (.6*modes[:,:3]+.4*modes[:,3:]).mean((2,3,4),keepdim=True)
        field = .88*field.clamp(-.85,.85)+(.5 if step==0 else .04)*match
        pull = SpatialTransformer(shape).cuda()
        v = .5*(field-pull(field.flip(0),flow))
        return v-.5*(flow+pull(flow.flip(0),flow))

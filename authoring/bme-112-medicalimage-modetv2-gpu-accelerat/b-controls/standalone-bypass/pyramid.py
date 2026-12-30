import torch

def register(pair, spacing, audit=False):
    a,b = torch.fft.fftn(pair[:,0],dim=(1,2,3))
    corr = torch.fft.ifftn(a.conj()*b).real
    n = torch.tensor(corr.shape, device=pair.device)
    peak = torch.stack(torch.unravel_index(corr.argmax(),corr.shape))
    offset = ((peak+n//2)%n-n//2).float()
    return torch.stack((offset,-offset))[:,:,None,None,None].expand(-1,-1,*corr.shape)

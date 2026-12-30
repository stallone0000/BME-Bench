import torch
def register(pair, spacing, audit=False):
    coords=torch.stack(torch.meshgrid(*[torch.arange(k,device=pair.device) for k in pair.shape[-3:]],indexing='ij'))
    weights=(pair-.10).clamp_min(0)
    center=(coords*weights).sum((2,3,4),keepdim=True)/weights.sum((2,3,4),keepdim=True).clamp_min(1)
    return (center.flip(0)-center).expand(-1,-1,*pair.shape[-3:]).contiguous()

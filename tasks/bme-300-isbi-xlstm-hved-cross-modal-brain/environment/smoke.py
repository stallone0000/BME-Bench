import torch
from engine import infer

torch.manual_seed(0)
base = torch.full((4, 12, 12, 12), .55)
mask = torch.tensor([True, False, True, False])
y = base.clone()
y[~mask] = 0
lib = torch.tensor([[0.,0,0,0],[-.15,-.2,.1,.29],[-.09,-.09,.32,.24],
                    [.39,-.04,.2,.1],[-.31,-.32,-.24,.42]])
lab, img = infer(y, base, mask, lib, torch.full((4,), .03), .7)
assert lab.shape == base.shape[1:] and img.shape == base.shape and torch.isfinite(img).all()
print('interface OK')

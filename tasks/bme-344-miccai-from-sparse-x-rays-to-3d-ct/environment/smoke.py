"""One import and interface check. No fidelity assertions."""
import torch
from prior import frozen
from diffusion import reconstruct
torch.set_num_threads(1)
with torch.no_grad():
    assert frozen()(torch.zeros(1,1,24,24,24), torch.tensor([250])).shape == (1,2,24,24,24)
print('Frozen prior OK')
a = torch.tensor([0.,1.5707963,.6,2.25])
blank = torch.full((4,24,1),20000.)
v,d = reconstruct(frozen(),a,blank,blank.expand(4,24,40).clone(),torch.tensor(0.))
print('Interface OK', v.shape, d.shape)

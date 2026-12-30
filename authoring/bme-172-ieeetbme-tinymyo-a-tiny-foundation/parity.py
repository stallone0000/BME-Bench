import sys
sys.path.insert(0, '/workspace')
sys.path.insert(0, '/source')
import torch
from receiver import Receiver
from device import load_device
from models.TinyMyo import TinyMyo
torch.manual_seed(816)
clean=load_device(Receiver)
raw=TinyMyo(img_size=200,patch_size=20,in_chans=16,embed_dim=48,n_layer=2,
            n_head=3,mlp_ratio=2,drop_path=0.,task='pretraining',num_classes=0)
raw.load_state_dict(clean.state_dict(),strict=True)
raw.eval().requires_grad_(False)
print('parameters',sum(p.numel() for p in raw.parameters()))
for n in (12,14,16):
    x=(torch.randn(2,16,200)*.15).requires_grad_()
    mask=(torch.rand(2,16,10)<.5).repeat_interleave(20,-1)
    pad=(torch.arange(16)[None,:]>=n).expand(2,-1)
    y=raw(x,mask,pad)
    z=clean(x,mask,pad)
    gy=torch.autograd.grad(y.square().sum(),x)[0]
    gz=torch.autograd.grad(z.square().sum(),x)[0]
    print(n,'forward max',float((y-z).detach().abs().max()),'backward max',float((gy-gz).abs().max()))
    torch.testing.assert_close(y,z)
    torch.testing.assert_close(gy,gz)

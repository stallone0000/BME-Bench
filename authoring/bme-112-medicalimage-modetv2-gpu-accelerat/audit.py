import torch
from operators import scores, LocalField
import torch.nn.functional as F
from itertools import product

torch.manual_seed(4242)
q = torch.randn(2,2,7,9,11,16,device='cuda')*.3
k = torch.randn_like(q)
bias = torch.randn(2,3,3,3,device='cuda')
kp = F.pad(k,(0,0,1,1,1,1,1,1))
native = scores(q,kp,bias)
offsets = list(product(range(3), repeat=3))
ref = torch.stack([(q*kp[:,:,a:a+7,b:b+9,c:c+11]).sum(-1)+bias[:,a,b,c].view(1,2,1,1,1)
                   for a,b,c in offsets],-1)
torch.testing.assert_close(native,ref,rtol=1e-5,atol=1e-6)
print('scores max abs', (native-ref).abs().max().item())
def flatten(t):
    return t.permute(0,2,3,4,1,5).flatten(-2)
mode = LocalField(32,2).cuda()(flatten(q),flatten(k),bias)
expected = (ref.softmax(-1) @ (q.new_tensor(offsets)-1)).movedim(-1,2).flatten(1,2)
torch.testing.assert_close(mode,expected,rtol=1e-5,atol=1e-6)
print('fields max abs', (mode-expected).abs().max().item())

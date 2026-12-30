"""Shape exercise with arbitrary values, not a quality test."""
import sys
import torch
from models import Encoder
from patch_embed import windows

torch.manual_seed(41)
p,l,w,n = 6,5,4,16
k = p-w+1
def sample(*shape):
    return torch.randn(*shape,dtype=torch.float64)

eye = torch.eye(n,dtype=torch.float64).repeat(k,1,1)
r = dict(mean=sample(p,n),sd=sample(p,n).abs()+.2,length=l,width=w,
         pilot=sample(p,n),pilot_sd=.5,kernel=torch.eye(p*l,dtype=torch.float64),
         mixing=eye,nuisance=.1*eye,motion=.2*eye,sigma=.1,
         fine=sample(k,n,n),coarse=sample(k,8,8,2))
model = Encoder().eval()
a,c = model(eye)
assert a.shape==r['fine'].shape and c.shape==r['coarse'].shape
print('encoder shapes OK')
if '--instrument-only' not in sys.argv:
    b,h = model.reconstruct(r)
    for x,shape in [(b,(p,n,n)),(h,(k,))]+[
            (windows(b,r['mean'],r['sd'],q),(p-q+1,n,n)) for q in (2,w)]:
        assert x.shape==shape and x.dtype==torch.float64 and torch.isfinite(x).all()
    print('output shapes OK')

import sys, torch
sys.path.insert(0, '/workspace')
from models import Encoder
from patch_embed import windows

torch.set_num_threads(1)
torch.manual_seed(179)
torch.use_deterministic_algorithms(True)
def check(x, shape):
    assert isinstance(x,torch.Tensor) and x.dtype==torch.float64 and x.device.type=='cpu'
    assert x.shape==shape and torch.isfinite(x).all()
    return x.detach().clone()

def preserved(r, path):
    original = torch.load(path, weights_only=True)
    assert r.keys()==original.keys()
    for key,v in original.items():
        torch.testing.assert_close(r[key],v,rtol=0,atol=0,equal_nan=True)


for i in range(int(sys.argv[1])):
    path = f'{i}.input'
    r = torch.load(path, weights_only=True)
    p = len(r['mean'])
    w = r['width']
    b,h = Encoder().eval().reconstruct(r)
    out = [check(b,(p,16,16)),check(h,(p-w+1,))]
    preserved(r,path)
    for d in (2,w):
        y = windows(b,r['mean'],r['sd'],d)
        out.append(check(y,(p-d+1,16,16)))
        preserved(r,path)
        assert torch.equal(b,out[0])
    assert torch.get_num_threads()==1
    with open(f'{i}.answer','wb') as f:
        for v in out:
            f.write(v.contiguous().numpy().tobytes())

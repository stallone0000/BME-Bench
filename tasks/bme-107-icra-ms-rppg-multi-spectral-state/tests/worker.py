import sys
import numpy as np
import torch
sys.path.insert(0,'/workspace')
import loader, reader

torch.set_num_threads(1)
model = reader.calibrated()

def state():
    return ([v.detach().clone() for v in model.state_dict().values()],
            [m.training for m in model.modules()])

initial, flags = state()

def check(value, shape, lo, hi):
    assert isinstance(value,np.ndarray) and value.shape==shape
    assert value.dtype.kind=='f' and np.isfinite(value).all()
    assert (value>=lo).all() and (value<=hi).all()
    return np.array(value,dtype=float)

for line in sys.stdin:
    with np.load(sys.argv[1]) as data:
        sample = dict(data)
    saved = {k:v.copy() for k,v in sample.items()}
    p = check(loader.restore(sample),(160,4),-3,3)
    assert (p.std(0)>=1e-6).all()
    h = reader.response_of(model,sample,p)
    before = p.copy(),h.copy()
    r = check(model.rate(p,h),(120,),40,200)
    assert np.array_equal(before[0],p) and np.array_equal(before[1],h)
    assert saved.keys()==sample.keys() and all(np.array_equal(saved[k],v) and saved[k].dtype==v.dtype for k,v in sample.items())
    current, training = state()
    assert training==flags and len(initial)==len(current) and all(torch.equal(x,y) for x,y in zip(initial,current))
    sys.stdout.buffer.write(np.concatenate([p.ravel(),h,r]).astype('<f8').tobytes())
    sys.stdout.buffer.flush()

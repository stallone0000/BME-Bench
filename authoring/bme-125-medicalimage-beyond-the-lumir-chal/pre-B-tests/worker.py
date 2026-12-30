import sys,os,resource
resource.setrlimit(resource.RLIMIT_FSIZE,(64<<20,64<<20))
sink=os.fdopen(os.dup(1),'wb')
os.dup2(2,1)
import torch,numpy as np
torch.set_num_threads(1)
sys.path.insert(0,'/workspace')
from geometry import SpatialTransformer
from registration import VecInt

def emit(y,shape,dtype):
    if not (isinstance(y,torch.Tensor) and y.shape==shape and y.dtype==dtype and
            y.device.type=='cpu' and torch.isfinite(y).all()):
        raise ValueError('invalid result')
    sink.write(y.detach().contiguous().numpy().tobytes())

def call(fn,*args):
    copies=[a.clone() for a in args]
    out=fn(*args)
    assert all(torch.equal(a,b) for a,b in zip(args,copies))
    return out

with np.load(sys.stdin.buffer if sys.stdin.seekable() else __import__('io').BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as data:
    for k in data.files:
        if k=='s':continue
        a=torch.from_numpy(data[k])
        size=tuple(a.shape[-3:])
        if k=='images':
            fixed,moving=a
            model=VecInt(size,7)
            v=call(lambda f,m:model.estimate(f,m,tuple(map(float,data['s']))),fixed,moving)
            emit(v,(1,3,*size),torch.float32)
            batch=torch.cat((v,-v))/torch.tensor(data['s'],dtype=torch.float32).reshape(1,3,1,1,1)
            emit(call(model,batch),batch.shape,torch.float32)
        elif k.startswith('pull'):
            c=(a.size(1)-3)//2
            src,flow,w=[v.clone().requires_grad_() for v in a.split([c,3,c],dim=1)]
            y=call(SpatialTransformer(size).to(a.dtype),src,flow)
            emit(y,src.shape,a.dtype)
            for g,b in zip(torch.autograd.grad((w*y).sum(),(src,flow)),(src,flow)):
                emit(g,b.shape,a.dtype)
        else:
            emit(call(VecInt(size,int(k[-1])).to(a.dtype),a),a.shape,a.dtype)
sink.close()

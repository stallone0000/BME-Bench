import os,sys,resource
import numpy as np
import torch
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
resource.setrlimit(resource.RLIMIT_NPROC,(0,0))
torch.set_num_threads(1)
torch.manual_seed(124)
np.random.seed(124)
src=sys.stdin.buffer
out=os.fdopen(os.dup(1),'wb',buffering=0)
os.dup2(2,1)
spatial=sys.argv[1]=='spatial'
name,n,shape,target=('SpatialAttentionHead',8,(8,8,8),(8,8)) if spatial else ('PulseTracker',4,(4,),(2,))
mod=type(sys)(sys.argv[1])
sys.modules[mod.__name__]=mod
with torch.no_grad():
    exec(compile(src.read(int(src.readline())),mod.__name__+'.py','exec'),vars(mod))
    while src.read(1)==b'S':
        model=getattr(mod,name)(n).eval()
        if not isinstance(model,torch.nn.Module):
            raise TypeError
        for _ in range(840):
            obs=np.frombuffer(src.read(8*int(np.prod(shape))),dtype='d').reshape(shape).copy()
            y=np.asarray(model(obs))
            if y.shape!=target or y.dtype.kind not in 'iuf':
                raise ValueError
            out.write(y.astype('d').tobytes())

import io, sys, struct
import os
reply=os.fdopen(os.dup(1),"wb")
os.dup2(2,1)
sys.path.insert(0,'.')
import numpy as np
import engine
from models.matching import Matching
from models.deform import Deformation

calls=[]
def snapshot(f):
    return {k:(id(v),v.shape,v.dtype,v.tobytes()) for k,v in f.items()}

def monitor(cls,name):
    method=getattr(cls,name)
    def wrapper(self,f,*args):
        before=snapshot(f)
        init=snapshot(dict(enumerate(map(np.asarray,args[0][1:])))) if args else {}
        out=tuple(method(self,f,*args))
        if before!=snapshot(f) or (args and init!=snapshot(dict(enumerate(map(np.asarray,args[0][1:]))))):
            raise ValueError('changed input')
        if any(np.asarray(v).dtype.kind not in 'iuf' for v in out):
            raise ValueError('non-real return')
        calls.append(name)
        return out
    setattr(cls,name,wrapper)

monitor(Matching,'forward')
monitor(Deformation,'register')
for i in range(120):
    if i%6==0: state=engine.Sequence()
    stream=sys.stdin.buffer
    size,=struct.unpack('<Q',stream.read(8))
    with np.load(io.BytesIO(stream.read(size)),allow_pickle=False) as data:
        raw=dict(data)
    calls.clear()
    result=engine.estimate(state.frame(raw))
    if calls!=['forward','register'] or result.shape!=(1630,): raise ValueError('execution')
    state.commit(raw,result)
    reply.write(result.tobytes())
    reply.flush()

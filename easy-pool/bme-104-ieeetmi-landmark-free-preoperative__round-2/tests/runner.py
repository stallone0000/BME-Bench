import os,sys,pickle
sys.path.insert(0,os.getcwd())
import numpy as np
import engine
from models.matching import Matching
from models.deform import Deformation

channel=os.fdopen(int(sys.argv[1]),'wb',buffering=0)
calls=[]
def checked(fn,label):
    def run(self,frame,*args):
        snapshot={k:(v,v.shape,v.dtype,v.tobytes()) for k,v in frame.items()}
        output=tuple(fn(self,frame,*args))
        if frame.keys()!=snapshot.keys():
            raise ValueError('frame keys changed')
        for k,(v,shape,dtype,data) in snapshot.items():
            if v is not frame[k] or v.shape!=shape or v.dtype!=dtype or v.tobytes()!=data:
                raise ValueError('input changed '+k)
        if any(np.iscomplexobj(x) for x in output):
            raise ValueError('complex output')
        calls.append(label)
        return output
    return run
Matching.forward=checked(Matching.forward,0)
Deformation.register=checked(Deformation.register,1)
for n in range(120):
    raw=pickle.load(sys.stdin.buffer)
    if n%6==0:
        state=engine.Sequence()
    calls.clear()
    packed=engine.estimate(state.frame(raw))
    if calls!=[0,1] or packed.shape!=(1630,):
        raise ValueError('stage or size mismatch')
    state.commit(raw,packed)
    channel.write(packed.astype('<f8').tobytes())

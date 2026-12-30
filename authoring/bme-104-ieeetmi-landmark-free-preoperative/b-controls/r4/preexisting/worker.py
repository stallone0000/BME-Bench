import os,sys,pickle
sys.path.insert(0,os.getcwd())
import numpy as np
import engine
from models.matching import Matching
from models.deform import Deformation

def snapshot(f):
    return {k:(id(a),a.shape,a.dtype,a.tobytes()) for k,a in f.items()}

calls=[]
def guard(cls,name):
    method=getattr(cls,name)
    def checked(self,frame,*args):
        before=snapshot(frame)
        init=[np.asarray(x).copy() for x in args[0]] if args else []
        out=method(self,frame,*args)
        values=[]
        for x in out:
            if np.iscomplexobj(x): raise ValueError('complex')
            values.append(np.array(x,dtype='<f8',copy=True))
        if before!=snapshot(frame) or any(not np.array_equal(x,y) for x,y in zip(init,args[0] if args else [])):
            raise ValueError('input mutation')
        calls.append(name)
        return tuple(values)
    setattr(cls,name,checked)
guard(Matching,'forward')
guard(Deformation,'register')
with os.fdopen(int(sys.argv[1]),'wb',buffering=0) as output:
    for i in range(120):
        raw=pickle.load(sys.stdin.buffer)
        if i%6==0: state=engine.Sequence()
        calls.clear()
        packet=engine.estimate(state.frame(raw))
        if not all(k in calls for k in ('forward','register')) or packet.shape!=(1630,):
            raise ValueError('missing stage or invalid reply')
        state.commit(raw,packet)
        output.write(packet.tobytes())

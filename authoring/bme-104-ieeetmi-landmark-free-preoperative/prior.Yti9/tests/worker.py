import os,sys,pickle,resource
sys.path.insert(0,os.getcwd())
out=os.fdopen(os.dup(1),'wb')
os.dup2(2,1)
resource.setrlimit(resource.RLIMIT_FSIZE,(32<<20,32<<20))
import numpy as np
import engine
from models.matching import Matching
from models.deform import Deformation

def guarded(method):
    def call(self,frame,*args):
        values=list(frame.values())+([] if not args else list(args[0][1:]))
        before=[x.tobytes() for x in values]
        result=method(self,frame,*args)
        if before!=[x.tobytes() for x in values] or any(np.iscomplexobj(x) for x in result):
            raise ValueError('modified input or complex output')
        return result
    return call

Matching.forward=guarded(Matching.forward)
Deformation.register=guarded(Deformation.register)
for i in range(36):
    raw=pickle.load(sys.stdin.buffer)
    try:
        data=engine.estimate(raw)
        if data.shape!=(1630,): raise ValueError()
    except Exception:
        data=np.full(1630,np.nan)
    out.write(data.tobytes())
    out.flush()

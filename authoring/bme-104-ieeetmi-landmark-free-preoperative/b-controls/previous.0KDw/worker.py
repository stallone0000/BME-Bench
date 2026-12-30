import os, sys, pickle, hashlib
import numpy as np

out = os.fdopen(os.dup(1),'wb',buffering=0)
os.dup2(2,1)
sys.path.insert(0,os.getcwd())
import engine
from models.matching import Matching
from models.deform import Deformation

events = []
def snapshot(frame):
    return {k:(id(a),a.dtype.str,a.shape,hashlib.sha256(a.tobytes()).digest()) for k,a in frame.items()}

def guard(method,label):
    def checked(self,frame,*args):
        before = snapshot(frame)
        result = tuple(method(self,frame,*args))
        if before != snapshot(frame):
            raise ValueError('modified frame')
        if any(np.asarray(v).dtype.kind not in 'iuf' for v in result):
            raise ValueError('non-real output')
        events.append(label)
        return result
    return checked

Matching.forward = guard(Matching.forward,1)
Deformation.register = guard(Deformation.register,2)
for j in range(18):
    state = engine.Sequence()
    for e in range(7):
        raw = pickle.load(sys.stdin.buffer)
        events.clear()
        packed = engine.estimate(state.frame(raw))
        if 1 not in events or 2 not in events:
            raise ValueError('stage skipped')
        state.commit(raw,packed)
        out.write(packed.tobytes())

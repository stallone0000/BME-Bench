import sys, os, pickle, struct
import numpy as np
out=os.fdopen(os.dup(1),'wb')
os.dup2(2,1)
sys.path.insert(0,os.getcwd())
from engine.factors import calibrate
from engine.optimization import Optimization
while True:
    try:
        c,S,H,W,*tail=pickle.load(sys.stdin.buffer)
    except EOFError:
        break
    try:
        if tail:
            a,b,d=calibrate(c,S,H,W,*tail)
            items=[a,b,d]
        else:
            items=[Optimization(c).plan(S,H,W)]
        buf=bytearray()
        for item in items:
            v=np.asarray(item)
            if v.dtype.kind not in 'iuf' or v.ndim>2:
                raise ValueError()
            buf.extend(struct.pack('<I',v.ndim))
            buf.extend(struct.pack('<'+'I'*v.ndim,*v.shape))
            buf.extend(v.astype('<f8').tobytes())
        out.write(buf)
    except Exception:
        out.write(struct.pack('<I',99))
    out.flush()

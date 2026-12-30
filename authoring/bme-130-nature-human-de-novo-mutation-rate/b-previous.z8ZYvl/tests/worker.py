import sys, os
from types import SimpleNamespace
import numpy as np

sys.path.insert(0,os.getcwd())
import panel
import consistency as c
import inheritance as h

def execute(raw):
    for a in vars(raw).values():
        a.flags.writeable=False
    required=(h.marker_table,h.convert_state,h.create_transition_matrix,h.powerset,
              c.residuals,c.eval_assignment)
    for fn in required:
        filename=fn.__code__.co_filename
        with open(filename,'rb') as f:
            prefix=f.read().partition(b'# EDIT BELOW\n')[0]
        if fn.__code__ not in compile(prefix,filename,'exec').co_consts:
            raise ValueError('replaced operator')
    seen=set()
    def trace(frame,action,arg):
        if action=='call':
            seen.add(frame.f_code)
        elif action=="return" and frame.f_code is required[-1].__code__:
            sys.setprofile(None)
    sys.setprofile(trace)
    try:
        out=panel.run(raw)
    finally:
        sys.setprofile(None)
    if any(fn.__code__ not in seen for fn in required):
        raise ValueError('missing pipeline stage')
    return out

with os.fdopen(int(sys.argv[1]),'wb') as stream:
    for i in range(int(sys.argv[2])):
        with np.load(f'{i}.npz',allow_pickle=False) as f:
            raw=SimpleNamespace(**dict(f))
        for x in execute(raw):
            stream.write(x.astype('<f8',copy=False).tobytes())
        stream.flush()

"""Unprivileged runner. Receives observations only."""
import os
import sys
import resource
from types import SimpleNamespace
from pathlib import Path
import numpy as np

resource.setrlimit(resource.RLIMIT_CORE,(0,0))
dest = os.fdopen(int(sys.argv[1]),'wb')
sys.path.insert(0,os.getcwd())
import panel
import consistency as m
import inheritance as h

functions = [panel.run,h.marker_table,h.powerset,h.create_transition_matrix,
             h.convert_state,m.residuals,m.eval_assignment,m.measure,h.infer]
codes = {f.__code__:f.__name__ for f in functions}
for f in functions:
    if Path(f.__code__.co_filename).resolve()!=Path.cwd()/(f.__module__+'.py'):
        raise RuntimeError('foreign operator')
    if f not in (m.measure,h.infer):
        src=Path(f.__module__+'.py').read_bytes().split(b'# EDIT BELOW')[0]
        if f.__code__ not in compile(src,f.__code__.co_filename,'exec').co_consts:
            raise RuntimeError('operator replaced')

def trace(frame,kind,value):
    if kind=='call' and frame.f_code in codes:
        seen.add(codes[frame.f_code])

for file in sorted(Path('.').glob('*.npz')):
    with np.load(file,allow_pickle=False) as data:
        raw=SimpleNamespace(**dict(data))
    before={key:x.copy() for key,x in vars(raw).items()}
    for x in vars(raw).values():
        x.flags.writeable=False
    seen=set()
    sys.setprofile(trace)
    output=panel.run(raw)
    sys.setprofile(None)
    if seen!=set(codes.values()):
        raise RuntimeError('pipeline bypass')
    if vars(raw).keys()!=before.keys() or any(not np.array_equal(x,getattr(raw,k))
                                             for k,x in before.items()):
        raise RuntimeError('modified inputs')
    for x in output:
        dest.write(x.tobytes())
    dest.flush()

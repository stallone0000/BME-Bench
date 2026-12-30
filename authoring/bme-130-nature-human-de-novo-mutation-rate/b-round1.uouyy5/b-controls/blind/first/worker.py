import os,sys,pickle,resource
from types import FunctionType
resource.setrlimit(resource.RLIMIT_FSIZE,(33554432,)*2)
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
resource.setrlimit(resource.RLIMIT_NPROC,(1,1))
sys.path.insert(0,os.getcwd())
import panel, consistency as c, inheritance as i
import numpy as np

seen=set()
guards=[]
def guard(module,name):
    f=getattr(module,name)
    code=f.__code__
    def checked(*args,**kwargs):
        if f.__code__ is not code: raise RuntimeError(name)
        result=f(*args,**kwargs)
        seen.add(name)
        return result
    guards.append((module,name,checked))
    setattr(module,name,checked)

for mod,names in [(c,'eval_assignment residuals measure'),
                  (i,'marker_table create_transition_matrix powerset convert_state infer')]:
    for name in names.split(): guard(mod,name)
for _ in range(720):
    raw=pickle.load(sys.stdin.buffer)
    for x in vars(raw).values(): x.flags.writeable=False
    seen.clear()
    result=panel.run(raw)
    for mod,name,fn in guards:
        if getattr(mod,name) is not fn or name not in seen: raise RuntimeError(name)
    for x in result: sys.stdout.buffer.write(x.tobytes())
    sys.stdout.buffer.flush()

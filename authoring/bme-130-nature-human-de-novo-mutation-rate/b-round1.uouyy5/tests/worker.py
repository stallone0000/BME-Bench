import os,sys,pickle,resource
from types import CodeType
stream=sys.stdout.buffer
sys.stdout=sys.stderr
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
    if name not in ('measure','infer'):
        with open(module.__file__,'rb') as src:
            prefix=src.read().split(b'# EDIT BELOW')[0]
        compiled=compile(prefix,module.__file__,'exec')
        if code not in [x for x in compiled.co_consts if isinstance(x,CodeType)]:
            raise RuntimeError('changed operator '+name)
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
for _ in range(int(sys.argv[1])):
    raw=pickle.load(sys.stdin.buffer)
    for x in vars(raw).values(): x.flags.writeable=False
    seen.clear()
    result=panel.run(raw)
    for mod,name,fn in guards:
        if getattr(mod,name) is not fn or name not in seen: raise RuntimeError(name)
    for x in result: stream.write(x.tobytes())
    stream.flush()

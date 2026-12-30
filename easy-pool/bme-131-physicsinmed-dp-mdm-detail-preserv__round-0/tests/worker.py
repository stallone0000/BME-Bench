import os, sys, resource
from pathlib import Path
import numpy as np

resource.setrlimit(resource.RLIMIT_CORE,(0,0))
resource.setrlimit(resource.RLIMIT_FSIZE,(1048576,1048576))
sys.path.insert(0,os.getcwd())
with np.load(sys.stdin.buffer) as f:
    scan = {k:f[k] for k in f.files}
scan['nav_noise']=float(scan['nav_noise'])
for x in scan.values():
    if isinstance(x,np.ndarray):
        x.flags.writeable=False
import engine, physics, sampling, SAKE

# Check calls from the actual scanner, including all intermediate interfaces.
counts = dict(project=0,pc_mean=0,estimate=0,update=0)
def observe(owner,key):
    original = getattr(owner,key)
    def traced(*args,**kwargs):
        out = original(*args,**kwargs)
        if sys._getframe(1).f_code is engine.reconstruct.__code__:
            counts[key]+=1
            for a in (out if key=='update' else (out,)):
                if type(a) is not np.ndarray or a.dtype.kind not in 'uifcb':
                    raise ValueError('array contract')
        return out
    setattr(owner,key,staticmethod(traced) if isinstance(vars(owner).get(key),staticmethod) else traced)

observe(engine,'project')
observe(engine,'pc_mean')
observe(engine.Prior,'estimate')
observe(engine.Receiver,'update')
fixed = [(mod,key,val) for mod in (engine,physics,sampling,SAKE)
         for key,val in vars(mod).items() if callable(val)]
z,p=engine.reconstruct(scan)
if counts!=dict(project=1,pc_mean=150,estimate=150,update=150):
    raise ValueError('scanner schedule')
if any(getattr(mod,key,None) is not val for mod,key,val in fixed if mod in (physics,engine)):
    raise ValueError('replaced fixed function')
os.write(int(sys.argv[1]),z.astype('<c8').tobytes()+p.astype('<f8').tobytes())

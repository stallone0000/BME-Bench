import os, sys, resource, io
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
resource.setrlimit(resource.RLIMIT_FSIZE,(1048576,1048576))
import numpy as np
with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as data:
    scan = {k:data[k] for k in data}
sys.path.insert(0,os.getcwd())
import physics, engine, SAKE, sampling

def require(ok):
    if not ok: raise ValueError('scanner invariant')

def array(x):
    require(type(x) is np.ndarray and x.dtype.kind in 'fiuc' and np.isfinite(x).all())

counts = [0]*4
def watch(fn,index):
    def checked(*args,**kwargs):
        require(sys._getframe(1).f_code is fixed_code)
        counts[index]+=1
        out = fn(*args,**kwargs)
        if index==3:
            p,g = out
            array(p)
            array(g)
            require(np.all(np.abs(p.astype(float)) <= [1.5,2,2]))
            return p,g
        array(out)
        return out
    return checked

fixed_code = engine.reconstruct.__code__
require(engine.LEVELS==25 and engine.project is SAKE.project and engine.pc_mean is sampling.pc_mean)
engine.project = watch(engine.project,0)
engine.Prior.estimate = watch(engine.Prior.estimate,1)
engine.pc_mean = watch(engine.pc_mean,2)
engine.Receiver.update = watch(engine.Receiver.update,3)
protected = [(m,k,f,f.__code__) for m in (engine,physics,SAKE,sampling)
             for k,f in vars(m).items() if hasattr(f,'__code__') and not isinstance(f,type)]
z,p = engine.reconstruct(scan)
require(counts==[4,600,600,600])
require(all(getattr(m,k) is f and f.__code__ is code for m,k,f,code in protected))
z,p = np.asarray(z,'c8'),np.asarray(p,'f8')
array(z)
array(p)
sys.stdout.flush()
with os.fdopen(int(sys.argv[1]),'wb') as out:
    out.write(z.tobytes()+p.tobytes()+np.array([resource.getrusage(resource.RUSAGE_SELF).ru_maxrss],'i8').tobytes())

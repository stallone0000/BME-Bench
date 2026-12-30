import os, sys, io, resource
import numpy as np

folder, fd = sys.argv[1:]
sys.path.insert(0,folder)
with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as archive:
    scan = dict(archive)
import engine, sampling, SAKE, physics

fixed = [(module,name,getattr(module,name)) for module,names in [
    (engine,'reconstruct grid encode decode pc_mean project Prior Receiver'),
    (physics,'fft2c ifft2c im2row row2im'),(sampling,'pc_mean k2wgt wgt2k'),
    (SAKE,'project')] for name in names.split()]
assert engine.pc_mean is sampling.pc_mean and engine.project is SAKE.project
assert engine.Prior is sampling.Prior and engine.Receiver is SAKE.Receiver
assert engine.LEVELS == 25
calls = {engine.pc_mean.__code__:0,engine.project.__code__:0,
         engine.decode.__code__:0,engine.encode.__code__:0}
def trace(frame,event,arg):
    if event=='call' and frame.f_code in calls and frame.f_back.f_code is engine.reconstruct.__code__:
        calls[frame.f_code]+=1

def guard(cls,name):
    original = getattr(cls,name)
    count = []
    def checked(self,*args):
        before = [a.tobytes() for a in args if isinstance(a,np.ndarray)]
        result = original(self,*args)
        assert before == [a.tobytes() for a in args if isinstance(a,np.ndarray)]
        for key,value in scan.items():
            assert np.array_equal(private[key],value)
        if name=='estimate':
            assert type(result) is np.ndarray
        else:
            assert all(type(a) is np.ndarray for a in result)
        count.append(args[-3:])
        return result
    init = cls.__init__
    def setup(self,values,*args):
        nonlocal private
        private = values
        saved = [a.tobytes() for a in args]
        init(self,values,*args)
        assert saved == [a.tobytes() for a in args]
    private = None
    cls.__init__ = setup
    setattr(cls,name,checked)
    return count

a = guard(engine.Prior,'estimate')
b = guard(engine.Receiver,'update')
sys.setprofile(trace)
z,p = engine.reconstruct(scan)
sys.setprofile(None)
assert all(getattr(m,n) is f for m,n,f in fixed)
assert list(calls.values()) == [150,1,151,300]
assert a == b == [(i,j,k) for i in range(25) for j in range(3) for k in (False,True)]
with os.fdopen(int(fd),'wb') as out:
    out.write(z.astype('c8').tobytes()+p.astype('f8').tobytes())
    out.write(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss.to_bytes(8,'little'))

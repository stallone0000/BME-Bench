import sys, os
import numpy as np
sys.path.insert(0,os.getcwd())
def guard(event,args):
    if event in ('subprocess.Popen','os.fork','os.system','os.posix_spawn','os.exec','socket.connect','socket.bind'):
        raise PermissionError(event)
sys.addaudithook(guard)
import pipeline
with np.load('input.npz',allow_pickle=False) as src:
    d = dict(src)
saved = {k:v.copy() for k,v in d.items()}
calls = set()
def monitor(frame,event,arg):
    if event == 'call':
        calls.add(frame.f_code)
expected = {f.__code__ for f in (pipeline.report,pipeline.recover_input,pipeline.fit_scan,
            pipeline.tracer_update,pipeline.windkessel_outflow_from_r_tau)}
sys.setprofile(monitor)
out = pipeline.report(d)
sys.setprofile(None)
if not expected <= calls or saved.keys()!=d.keys() or any(
        v.dtype!=d[k].dtype or not np.array_equal(v,d[k],equal_nan=True) for k,v in saved.items()):
    raise ValueError('execution or input integrity')
with open('output','wb') as dst:
    for name,shape in zip(('arterial','parameters','states','maps'),
                          ((36,60),(36,32,7),(36,32,3,60),(36,32,3))):
        v = out[name]
        if type(v)!=np.ndarray or v.dtype!=np.float64 or v.shape!=shape:
            raise ValueError(name)
        v.tofile(dst)

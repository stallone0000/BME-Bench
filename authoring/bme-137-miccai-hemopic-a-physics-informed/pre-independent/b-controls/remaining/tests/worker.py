import sys,os
sys.path.insert(0,os.getcwd())
import numpy as np
with np.load('input.npz',allow_pickle=False) as src:
    data=dict(src)
def snapshot():
    return {k:(v.shape,v.dtype,v.tobytes()) for k,v in data.items()}
before=snapshot()
import pipeline as pl
from models import models_tracer as mt, models_windkessel as mw
calls=[]
def trace(frame,event,arg):
    if event=='call' and frame.f_code in required:
        calls.append(frame.f_code)
required=[pl.report.__code__,pl.recover_input.__code__,pl.fit_scan.__code__,
          mw.windkessel_outflow_from_r_tau.__code__,mt.tracer_update.__code__]
for fun,src in zip(required,['pipeline','core/preprocessing','core/roi_fit','models/models_windkessel','models/models_tracer']):
    if os.path.realpath(fun.co_filename)!=os.path.abspath(src+'.py'):
        raise ValueError('source')
sys.setprofile(trace)
out=pl.report(data)
sys.setprofile(None)
if any(f not in calls for f in required) or before!=snapshot():
    raise ValueError('execution or mutation')
with open('out/raw','wb') as dest:
    for key,shape in zip(('arterial','parameters','states','maps'),((36,60),(36,32,7),(36,32,3,60),(36,32,3))):
        arr=out[key]
        if type(arr)!=np.ndarray or arr.dtype!=np.float64 or arr.shape!=shape:
            raise ValueError(key)
        dest.write(arr.tobytes())

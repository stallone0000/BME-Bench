import os,sys,io
import numpy as np
with np.load(io.BytesIO(sys.stdin.buffer.read())) as inp:
    data=dict(inp)
snapshot={k:v.copy() for k,v in data.items()}
def guard(event,args):
    if event in ('subprocess.Popen','os.system','os.fork','os.posix_spawn','os.exec','socket.connect','socket.bind'):
        raise PermissionError(event)
    if event=='open' and isinstance(args[0],(str,bytes)):
        path=os.path.realpath(os.fsdecode(args[0]))
        if path.startswith(('/tests/','/workspace/','/logs/')):
            raise PermissionError(path)
sys.addaudithook(guard)
sys.path.insert(0,os.getcwd())
import pipeline
from models import models_tracer,models_windkessel
for fn,mod in [(pipeline.report,'pipeline'),(pipeline.tracer_update,'models/models_tracer'),
               (pipeline.windkessel_outflow_from_r_tau,'models/models_windkessel')]:
    if fn.__code__.co_filename!=os.path.abspath(mod+'.py'):
        raise ValueError('replaced report or model')
result=pipeline.report(data)
if data.keys()!=snapshot.keys() or any(data[k].dtype!=v.dtype or not np.array_equal(data[k],v,equal_nan=True) for k,v in snapshot.items()):
    raise ValueError('mutated data')
with open('output','xb') as out:
    for key,shape in zip(('arterial','parameters','states','maps'),[(36,60),(36,32,7),(36,32,3,60),(36,32,3)]):
        x=result[key]
        if type(x)!=np.ndarray or x.dtype!=np.float64 or x.shape!=shape:
            raise ValueError(key)
        out.write(x.tobytes())

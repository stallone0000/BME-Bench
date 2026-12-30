import sys,os,hashlib,types
from pathlib import Path
import numpy as np
sys.path.insert(0,os.getcwd())
import predict as p, integral_transform as it
M=p.ModelInference
def require(ok,msg):
    if not ok: raise ValueError(msg)

def check_source(mod,objects):
    src=Path(mod.__name__+'.py').resolve()
    require(Path(mod.__file__).resolve()==src,'source')
    code=compile(src.read_bytes(),str(src),'exec')
    def walk(c):
        yield c
        for a in c.co_consts:
            if isinstance(a,types.CodeType): yield from walk(a)
    codes=list(walk(code))
    for obj in objects:
        require(obj.__code__==next(c for c in codes if c.co_qualname==obj.__qualname__),'binding')

fixed=[M.__init__,M.run,M.predict,M.set_Diso,M.set_pacingsite,p.Sample.clone]
project=[it.project,it.IntegralTransform.forward,it.CRSNeighborFormat.forward,it.CRSNeighborFormat.CRS_neighbor_format,it.edge_features]
check_source(p,fixed)
check_source(it,project)
def bindings():
    return (p.ModelInference,p.Sample,M.__init__,M.run,M.predict,M.set_Diso,M.set_pacingsite,
            p.Sample.clone,p.edge_features,it.edge_features,it.project,it.IntegralTransform.forward,
            it.CRSNeighborFormat.forward,it.CRSNeighborFormat.CRS_neighbor_format)
initial=bindings()
require(p.edge_features is it.edge_features,'edge binding')
mon=sys.monitoring
mon.use_tool_id(3,'path')
hits={}
def enter(code,offset):
    hits[code]=hits.get(code,0)+1
mon.register_callback(3,mon.events.PY_START,enter)
tracked=[fn.__code__ for fn in fixed+[it.edge_features]]
for code in tracked: mon.set_local_events(3,code,mon.events.PY_START)
def snapshot(c):
    return {k:(id(v),type(v),v.dtype,v.shape,v.tobytes()) for k,v in c.items()}
for i in range(40):
    with np.load(f'../in/{i}.npz') as data: c=dict(data)
    before=snapshot(c)
    hits.clear()
    model=M(c)
    out=model.run()
    require(bindings()==initial and all(hits.get(x,0)>0 for x in tracked) and hits[tracked[5]]>=2,'path')
    require(snapshot(c)==before,'mutation')
    require(isinstance(out,dict),'return type')
    ans={k:out[k] for k in ('coeff','focus','d','maps','lead','picks')}
    for k,shape in dict(program=len(c['leads']),recovery=6,offset=len(c['contacts']),skew=(6,8)).items():
        ans[k]=getattr(model,k,np.zeros(shape))
    ans={k:np.asarray(v) for k,v in ans.items()}
    require(all(v.dtype.kind in 'iuf' and v.size<=150000 for v in ans.values()),'numeric')
    np.savez(f'../out/{i}.npz',**ans)

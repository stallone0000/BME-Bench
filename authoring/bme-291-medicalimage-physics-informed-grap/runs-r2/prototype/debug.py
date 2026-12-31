from pathlib import Path
import sys,time,numpy as np
from types import SimpleNamespace
A=Path(__file__).resolve().parent
T=A.parents[1]/'tasks'/A.name
sys.path.insert(0,str(T/'tests'))
import run_verifier as r
for p in ('background','reconstruct'):
 exec((T/'solution'/(p+'.py')).read_text().replace('        field = velocity()', '''        field = velocity()
        print(step,round(np.linalg.norm(field-reference[nodes]@d.axes)/np.linalg.norm(reference[nodes]),3), np.round(cal[5:,0],2))''').replace('field-reference[nodes]', 'field-reference[nodes]'))
for i in range(int(sys.argv[1])):
 for name,cfg in [("R06",r.REGIMES["R06"])]:
  d,v=r.generate_case(np.random.default_rng(i*8+cfg['seed']),cfg)
  reference=v; t=time.time()
  ns=SimpleNamespace(**d)
  u=reconstruct(ns,ns.measure-background(ns)[:,None,:])
  dt=time.time()-t
  C,M,Tau=r.indep_diagnostics(ns.pos,ns.edge_index,ns.wall,ns.normal,u)
  m,e=r.validate_case_output(d,v,dict(ok=True,u=u,C=C,M=M,T=Tau))
  print(i,name,round(dt,3),np.round(m,4),e,flush=True)

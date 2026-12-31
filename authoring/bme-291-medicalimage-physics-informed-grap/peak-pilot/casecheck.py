from pathlib import Path
import sys,time,numpy as np
from types import SimpleNamespace
A=Path(__file__).resolve().parent
T=A.parents[1]/'tasks'/A.name
sys.path.insert(0,str(T/'tests'))
import run_verifier as r
for p in ('background','reconstruct'):
 exec((T/'solution'/(p+'.py') if p=='background' else Path('proposed.py')).read_text())
for seed in [r.SEED,int(Path('validation.seed').read_text())]:
 cfg=r.REGIMES['R06']
 rng=np.random.default_rng([seed,cfg['seed']])
 for i in range(r.CASES_PER_REGIME):
  d,v=r.generate_case(rng,cfg)
  ns=SimpleNamespace(**d)
  u=reconstruct(ns,ns.measure-background(ns)[:,None,:])
  def peak(f):
   p=np.zeros_like(ns.radius)
   np.maximum.at(p,ns.section,(f@ns.axes)[:,2])
   return p
  m=(peak(u)-peak(v))*np.pi*ns.radius**2/ns.flux
  print(seed,i,np.mean(m*m)**.5,np.mean(m),np.linalg.norm(u-v)/np.linalg.norm(v),ns.venc,ns.high,ns.flux/np.pi/np.mean(ns.radius)**2,flush=True)

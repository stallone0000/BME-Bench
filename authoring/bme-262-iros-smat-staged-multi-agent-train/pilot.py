import numpy as np,sys
from pathlib import Path
d=Path(__file__).resolve().parents[2]/'tasks'/Path(__file__).resolve().parent.name
e=d/'environment'
sys.path[0:0]=[str(d/'tests'),str(e)]
import verify as v
import exo_policy as ep
exec((d/'solution/adaptation.py').read_text(),ep.__dict__)
rows=[]
for i in range(24):
 spec=v.make_12_trial_specs()[i%12]
 spec.seed+=int(sys.argv[1])+(103971 if i>=12 else 0)
 rng=np.random.default_rng([spec.seed,314])
 spec.phi0 += rng.uniform(-np.pi,np.pi)
 spec.rho = tuple(np.clip(np.array(spec.rho) + rng.uniform(-.04,.04,2),.30,.70))
 spec.inertia = tuple(np.clip(np.array(spec.inertia) + rng.uniform(-.08,.08,2),1.3,2.3))
 td=v.build_trial_data(spec,v.GaitBasis(e/'hips.txt'))
 orig=v.measure
 truth=[]
 def measure(*args):
    truth.append(np.r_[args[2],args[3]])
    return orig(*args)
 v.measure=measure
 r=v.run_closed_loop_trial(ep.Controller,td,e/'net.npy',record_traces=True)
 v.measure=orig
 rows.append(list(r['metrics'].values()))
 print(i,rows[-1],flush=True)
print(np.mean(rows,axis=0),np.max(rows,axis=0))

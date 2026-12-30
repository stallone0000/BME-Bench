"""Private diagnostic. Only shorten the measurement horizon, never refit an output."""
import inspect
import numpy as np
import verify as v
from sfs import evaluate,lift_cm_aux
from collections import OrderedDict
source=inspect.getsource(v.score_replay)
def scorer(n):
    assert source.count('range(1, 7)')==1
    ns=dict(vars(v))
    exec(source.replace('range(1, 7)',f'range(1, {n+1})'),ns)
    return ns['score_replay']
scores=[scorer(n) for n in range(2,7)]
out=[]
for name,ns,r,cap,hist in v.PANEL_SPECS:
    aux=lift_cm_aux(OrderedDict(zip('AB',np.add(ns,1))),[('A','B'),('B','A')])
    weights=v.ascertainment_weights(*ns)
    pulses=[v.pulse_matrix(*ns,i,p) for i,p in v.PULSES]
    for label,k,seed,e in hist:
        x,f=v.solve_ref(aux,e)
        cache=evaluate(ns,e,r,v.make_probes(len(f[0]),k,seed))
        h=v.decode_H(*cache[:5])
        ratios=[max(fn(h,x,f,*weights,pulses)[0]/cap) for fn in scores]
        print(label,*ratios,flush=True)
        out.append(ratios)
print('passing history counts through 2, 3, 4, 5, 6:',(np.array(out)<=1).sum(axis=0))

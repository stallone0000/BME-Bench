#!/bin/bash
set -eu
/solution/solve.sh
sed -i '/^    return x\[:,:8\]/i\    global result\n    result = shifts,gain,u,beta,routes,table' circuit.py
PYTHONPATH=/tests python3 -u - <<'PY'
import circuit, workloads as w
from time import monotonic
import numpy as np
d=circuit.DualBlock()
for rep in range(10):
 for i in [4,0,1]:
    c = w.REGIMES[i]
    r,t=w.generate_recording(8561000+i*100+rep,c)
    start=monotonic()
    m,h,f=d.restore(r)
    shifts,gain,u,beta,routes,table=circuit.result
    mis=(routes!=t["route"]).sum(0)
    mae=np.mean(abs(m-t['X'][:,:8]))
    print(c,rep,round(monotonic()-start,2),'clock',np.count_nonzero(shifts!=t["delta"]),'gain',np.count_nonzero(abs(gain[::32]/t["g"]-1)>.1),'route',np.minimum(mis,48-mis).sum(),'beta std',round(np.std(beta.ravel()-t['beta']),3),'mae',round(mae,4),'brier',round(np.mean(((t['S']==0)-h)**2),4),flush=True)
PY

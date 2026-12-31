#!/bin/bash
set -eu
/solution/solve.sh
sed -i '/^    return x\[:,:8\]/i\    global result\n    result = shifts,gain,u,absolute,slope,power' circuit.py
sed 's/"offsets": offsets/"offsets": offsets,"gain":ranges,"u":coupling/' /tests/workloads.py > workloads.py
python3 -u - <<'PY'
import circuit, workloads as w
from time import monotonic
import numpy as np
for i in [3,2]:
  c=w.SCORED_REGIMES[i]
  for rep in ([1,4,5] if i==3 else [3,4]):
    r,t=w.generate_recording(c,380000+i*97+rep*13)
    start=monotonic()
    m,h,f=circuit.infer(**r)
    shifts,gain,u,absolute,slope,power=circuit.result
    for k in np.where(abs(gain[::32]/t["gain"]-1).max(1)>.1)[0][:5]: print(k, np.round([t["gain"][k],gain[32*k],slope[k],np.exp(absolute[k]),power[k]],2))
    d=((m-t["X"][:,:8])**2).reshape(-1,256).mean(1)
    print(c["name"],rep,round(monotonic()-start,2),np.count_nonzero(shifts!=t["offsets"].T),np.count_nonzero(abs(gain[::32]/t["gain"]-1)>.1),np.std(u-t["u"]),d.mean(),d.max(),flush=True)
PY
exit

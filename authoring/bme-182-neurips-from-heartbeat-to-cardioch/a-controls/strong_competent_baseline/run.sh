#!/bin/bash
set -eu
cd /workspace
bash /solution/solve.sh
python3 - <<'PY'
from pathlib import Path
p=Path('ecg_mesh_model.py')
s=p.read_text()
a=s.index('    shift = np.array(')
b=s.index('        ht = h.swapaxes',a)
s=s[:a]+'''    # Graduated Huber regression, with the calibrated per-coordinate
    # noise level and the same joint causal prediction and motion fit.
    effective = y
    for it in range(13):
        predicted = (h@state[..., None])[..., 0]
        r = y-predicted
        spread2 = std**2 + (.45*.52**it)**2
        w = 1/(spread2*np.maximum(1., abs(r)/(1.5*np.sqrt(spread2))))
'''+s[b:]
p.write_text(s)
PY

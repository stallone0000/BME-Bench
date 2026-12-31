#!/bin/bash
set -eu
bash /solution/solve.sh
# Uniform reserve and pick the least mean miss among minimum-size masks.
sed -i '/^def optimize/,$d' /workspace/planning.py
cat >> /workspace/planning.py <<'PY'
def optimize(c,m):
    valid,p,ref=options(c,m)
    f=min(valid,key=lambda f:(sizes[f],m[:,f].mean()))
    if not f:
        return 0,np.zeros_like(c['bath'])
    return delivery(c,[f],p,ref,np.ones((3,12)))
PY
python3 smoke.py

#!/bin/bash
set -eu
bash /solution/solve.sh
cd /workspace
sed -i '/^def search/,$d' planning.py
cat >> planning.py <<'PY'

def optimize(c,m):
    # Least residual at minimum cardinality, then minimize the
    # full-volume organ envelopes. No subvolume adaptation.
    valid = fields(c,m)
    f = valid[(bits[valid].sum(1)+m[:,valid].mean(0)).argmin()]
    w = refine(c,f,np.ones((3,12),bool))
    return int(f),w
PY

#!/bin/bash
set -eu
bash /solution/solve.sh
cd /workspace
sed -i '/^def optimize/,$d' planning.py
cat >> planning.py <<'PY'
def optimize(c, m):
    valid = fields(c, m)
    f = min(valid, key=lambda f: (sizes[f], m[:, f].mean()))
    delivery = Delivery(c, max(1, sizes[f]))
    delivery.initial = np.r_[.025 * delivery.bath, np.ones(36)]
    w, _ = next(delivery.plans(f))
    return int(f), w
PY

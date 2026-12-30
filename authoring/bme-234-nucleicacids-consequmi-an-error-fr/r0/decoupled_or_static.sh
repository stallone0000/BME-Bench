#!/bin/bash
set -eu
/solution/solve.sh
# Rank-stratified thinning of the full-depth agreement curve.
sed -i '/    centered =/,$d' engine.py
cat >> engine.py <<'PY'
    order=np.argsort(edit.mean(1),kind="stable")
    ids=order[((np.arange(k)+.5)*len(order)/k).astype(int)]
    return z,ids
PY

#!/bin/bash
set -eu
cat > /workspace/reconstruct.py <<'PY'
import numpy as np
def predict(wearable, ids, ref):
    bank = ref.reshape(-1,13,200)
    d = wearable[:,None]-bank[None,:,ids]
    cost = np.mean(np.abs(d),(-1,-2))
    return bank[cost.argmin(1),:12]
PY
python3 - <<'PY'
from reconstruct import *
r=np.random.default_rng(5).normal(size=(2,9,13,200))
ids=np.array([1,12])
x=r[0,:2,ids,:].transpose(1,0,2)
result=predict(x,ids,r)
assert np.allclose(result,r[0,:2,:12])
print('Independent dictionary implementation checked')
PY

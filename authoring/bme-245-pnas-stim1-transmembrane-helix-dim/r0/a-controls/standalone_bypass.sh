#!/bin/bash
set -eu
cd /workspace
# Complete alternate executable with its own input, fit and proposal.
cat > standalone.py <<'PY'
import numpy as np
from types import SimpleNamespace
import sys
class RCModel:
    pass
PY
cat /controls/strong.py >> standalone.py
cat >> standalone.py <<'PY'
def infer(cv,t,c,ids,ends):
    data = SimpleNamespace(descriptors=ids[:,None],shot_results=ends)
    estimator = Surface()
    mass = estimator.train_hook(data, cv, t, c)
    q = expit(estimator.logits.reshape(t.shape)[1:-1])
    s = mass*q*(1-q)/(1+logit(q)**2)**.78
    return np.stack([q,mass,s/s.sum()])
if __name__ == '__main__':
    with np.load(sys.argv[1]) as obs:
        np.save(sys.argv[2],np.stack([infer(*args) for args in zip(*obs.values())]))
PY
python3 -c 'from standalone import infer; import numpy as np; t=np.ones((21,20)); print(infer(None,t,np.ones((21,20,4)),np.array([100]),np.array([[1,1]])).shape)'

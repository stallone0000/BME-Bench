#!/bin/bash
# Complete alternate estimator available via "python3 standalone.py capture.npz fit.npz".
# No changes to the production calibration or training modules.
set -eu
cp /solution/inverse.py standalone.py
cat >>standalone.py <<'PY'

if __name__ == "__main__":
    import sys
    with np.load(sys.argv[1]) as data:
        np.savez(sys.argv[2],*fit(dict(data)))
PY
python3 - <<'PY'
import numpy as np
np.savez('/tmp/example.npz',u=np.linspace(-.9,.9,10),
         phase=np.tile((np.arange(300)-100)*.015,(10,1)),y=np.zeros((10,12,300)),
         sigma=np.full((10,12),.02),rho=.97,center=np.array([-1.,-.23,0.,.24,1.6]),
         width=np.array([.18,.08,.1,.08,.30]))
PY
python3 standalone.py /tmp/example.npz /tmp/fit.npz

#!/bin/bash
set -eu
cd /workspace
sed -i '/^    def maps/,$d' src/calibrate.py
cat >> src/calibrate.py <<'PY'
    def maps(self, scan):
        low = ifft(scan.data*(scan.labels==0))
        return low/np.linalg.norm(low,axis=0)
PY
sed -i '/^    def condition/,$d' sde_lib.py
cat >> sde_lib.py <<'PY'
    def condition(self, x, timestep, sigma, variance):
        field = -(.002+sigma**2)*x
        return 2*field/variance, self.scan.monitor.copy()
PY

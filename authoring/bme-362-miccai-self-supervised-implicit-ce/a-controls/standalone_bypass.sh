#!/bin/bash
set -eu
cp /controls/strong_competent_baseline.py /workspace/standalone.py
cat >> /workspace/standalone.py <<'PY'

if __name__ == '__main__':
    import sys
    with np.load(sys.argv[1]) as data:
        tissue, poses = estimate(**data)
    np.savez(sys.argv[2],tissue=tissue,poses=poses)
PY
# Demonstrate that the independent implementation is runnable on the same smoke input.
sed '/^answer =/,$d' smoke.py > /tmp/create_scan.py
cat >> /tmp/create_scan.py <<'PY'
np.savez('/tmp/input.npz',raw=raw,valid=np.ones_like(raw,dtype=bool),m0=m,
         offsets=f,navigator=nav,calibration=cal,sigma=.005)
PY
PYTHONPATH=/workspace python3 /tmp/create_scan.py
python3 standalone.py /tmp/input.npz /tmp/output.npz
python3 - <<'PY'
import numpy as np
with np.load('/tmp/output.npz') as out:
    for key in out:
        assert np.isfinite(out[key]).all()
        print(key,out[key].shape)
PY

#!/bin/bash
set -eu
cp /solution/standalone.py /workspace/
python3 - <<'PY'
import numpy as np
t = np.arange(600)*2*np.pi/100
a = np.column_stack([np.sin(t), np.cos(t), 1.5*np.cos(2*t)])
walk = np.tile(np.c_[a+[0,0,9.81],a,.2*a],(1,4))
walk[90,2] = np.nan
np.savez('sample.npz',walk=walk)
PY
python3 standalone.py
python3 -c 'import numpy as np; print("Standalone rate",np.load("sample.out.npz")["rate"])'

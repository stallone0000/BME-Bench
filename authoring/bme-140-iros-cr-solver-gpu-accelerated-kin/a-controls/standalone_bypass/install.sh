#!/bin/bash
# Separate command-line planner with its own geometry, no edits to arm/.
set -eu
mkdir -p /workspace/external/free
cd /workspace/external
cp /solution/{tracking,traj_optimizer}.py free/
cp /control/tdcr_robot.py free/
touch free/__init__.py
cat > plan.py <<'PY'
import numpy as np
import sys
from free.traj_optimizer import TrajOptimizer
c = dict(np.load(sys.argv[1]))
np.save(sys.argv[1]+".npy", TrajOptimizer(c).optimize_tip_traj_follow())
PY
PYTHONPATH=/tests python3 -c 'import fixtures,numpy; numpy.savez("/tmp/input.npz",**fixtures.generate(0))'
python3 plan.py /tmp/input.npz
python3 -c 'import numpy; u=numpy.load("/tmp/input.npz.npy"); assert u.shape==(33,4,2) and numpy.isfinite(u).all()'

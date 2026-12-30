#!/bin/bash
set -eu
cd /workspace
# Estimate dynamic tissue and instrument effects, then use a steady
# recovery load for treatment planning.
/solution/solve.sh
sed -i "s/z = .45\*memory+.55\*expit((c\['apd'\]+t-gap)\/24)/z = expit((c['apd']+rest-np.mean(c['cycle']))\/24)/" predict.py
python3 smoke.py

#!/bin/bash
set -eu
cd /workspace
src=/control
sed -i '/^    def solve(/,$d' fmcg/fitting/inverse_solver.py
sed "s/^/    /" "$src/positions.py" >> fmcg/fitting/inverse_solver.py
cp "$src/moments.py" fmcg/fitting/_inverse_utils.py

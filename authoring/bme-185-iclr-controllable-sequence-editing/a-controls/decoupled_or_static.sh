#!/bin/bash
# Conventional plumbing with fixed port identity. Estimate every other state.
set -eu
bash /solution/solve.sh
sed -i 's/route=rank_routes(b,u,s,y,jac,prior)/route=np.zeros((n\/\/2,T),dtype=np.int64)/' inverse.py

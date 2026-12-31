#!/bin/bash
# A single estimated return path with full fitting of electrode sensitivity.
set -eu
/solution/solve.sh
sed -i '/routes, table = initialize(y,valid)/a\    routes.fill(0)\n    table[:] = table.mean(0)' circuit.py
sed -i '/if it in (1,3,6,9):/,/^        w,power,norms/{ /^        w,power,norms/!d; }' circuit.py

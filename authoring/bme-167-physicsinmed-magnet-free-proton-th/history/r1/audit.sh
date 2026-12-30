#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results/r1
cmp a-controls/transport.inc "../../tasks/$(basename "$PWD")/solution/transport.inc"
bash run.sh 'bash /solution/solve.sh
python3 smoke.py
export PYTHONPATH=/workspace:/tests
python3 /private/development/check_edges.py
cp Simulations/SimuPT.py /tmp/transport.py
sed -i "s/np.minimum(left + 1, last)/left + 1/" Simulations/SimuPT.py
if python3 /private/development/check_edges.py 2>/tmp/upper; then exit 1; fi
grep "IndexError: index 41" /tmp/upper
sed "s/0.0, last)/-10.0, last)/" /tmp/transport.py > Simulations/SimuPT.py
if python3 /private/development/check_edges.py 2>/tmp/lower; then exit 1; fi
grep "Mismatched elements" /tmp/lower
sed "s/w\*2000\*jac/w*2000/" /tmp/transport.py > Simulations/SimuPT.py
if python3 /private/development/check_edges.py 2>/tmp/volume; then exit 1; fi
grep "Mismatched elements" /tmp/volume
cp /tmp/transport.py Simulations/SimuPT.py
sed -i "s/t=g+d/t=g/" TimeCalculation/SVB.py
python3 -c "from hidden_suite import build_edge_audit_cases
from ref_engine import ref_points
from TimeCalculation.SVB import OrderPoints_SVB
import numpy as np
case = build_edge_audit_cases()[0][1]
starts = [p.t for p in OrderPoints_SVB().get_time_point(case)]
error = np.max(np.abs(starts - ref_points(case)[:,3]))
print(\"Start time error without delay (ms)\", error)
assert error > 1e-9"' | tee results/r1/edges.log

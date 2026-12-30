#!/bin/bash
set -euo pipefail
# Full Round 2 Oracle Stage 1 + Stage 2 ignoring the hierarchical GE1/GE2 GCN branches.
bash /solution/solve.sh
python3 - <<'PY'
from pathlib import Path
p = Path('/workspace/trajectory.py')
s = p.read_text()
assert 'direct_scale * U + 0.5 * (G1 + G2b)' in s
s = s.replace('direct_scale * U + 0.5 * (G1 + G2b)', 'U')
old_du = '''            dU = (direct_scale * dOut_const
                  + 0.5 * gc_vjp(dOut_const, c1, adj1_T, p1)
                  + gc_vjp(0.5 * gc_vjp(dOut_const, c2b, adj2_T, p2b), c2a, adj2_T, p2a))'''
assert old_du in s
s = s.replace(old_du, '            dU = dOut_const')
p.write_text(s)
PY

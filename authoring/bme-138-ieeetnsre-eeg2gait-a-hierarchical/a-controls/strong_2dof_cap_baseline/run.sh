#!/bin/bash
set -euo pipefail
# Full Round 2 Oracle Stage 1 + Stage 2, omitting ONLY 3-DOF in-plane cap twist theta (theta == 0).
bash /solution/solve.sh
python3 - <<'PY'
from pathlib import Path
p = Path('/workspace/graph.py')
s = p.read_text()
assert 'G_theta = -xyz[:, 1:2] * gradient[0] + xyz[:, 0:1] * gradient[1]' in s
s = s.replace('G_theta = -xyz[:, 1:2] * gradient[0] + xyz[:, 0:1] * gradient[1]', 'G_theta = np.zeros_like(lead)')
p.write_text(s)
PY

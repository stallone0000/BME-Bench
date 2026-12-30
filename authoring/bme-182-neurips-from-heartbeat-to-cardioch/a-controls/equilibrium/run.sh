#!/bin/bash
set -eu
cd /workspace
bash /solution/solve.sh
# Treat an unknown reseating load as an isotropic in-plane disturbance.
# Var(1.85*R_m e1) summed over both axes is 1.85^2*(1-E[cos]^2).
# Differencing two independent detents doubles it, then split equally.
python3 - <<'PY'
from pathlib import Path
p = Path('ecg_mesh_model.py')
s = p.read_text().replace('''    m[:, 28:] += s['impulse'] + (1-a[..., 0])*m[:, 25:28]''','''    shock = 1.85**2*(1-np.mean(np.cos(np.arange(-3,4)*np.pi/12))**2)
    Q[:, 28:30, 28:30] += shock*s['unlocked'][:,None,None]*np.eye(2)
    m[:, 28:] += (1-a[..., 0])*m[:, 25:28]''')
assert 'shock =' in s
p.write_text(s)
PY

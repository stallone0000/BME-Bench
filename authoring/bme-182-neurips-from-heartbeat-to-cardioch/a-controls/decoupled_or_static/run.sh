#!/bin/bash
set -eu
cd /workspace
bash /solution/solve.sh
python3 - <<'PY'
from pathlib import Path
p=Path('ecg_mesh_model.py')
s=p.read_text()
a=s.index('    r, d, a = (s[k]')
b=s.index('    return m, np.linalg.inv(Q)',a)
s=s[:a]+'''    # Independent snapshot inversion, using the exact unconditional
    # load / pose covariance at the current tick, without data history.
    n = len(s['drift'])
    a = s['retention']
    if s['tick'] == 0:
        model.cross = model.variance = np.zeros(n)
        model.offset = np.zeros((n,3))
    cross = model.cross*s['drift']
    model.variance = (a*a*model.variance + (1-a)**2 +
                      2*a*(1-a)*cross + .035**2)
    model.cross = a*cross + 1-a
    Q = np.zeros((n,31,31))
    Q[:, :25, :25] = np.kron(s['cov'], np.eye(5))
    Q[:, 25:28, 25:28] = np.eye(3)
    Q[:, 25:28, 28:] = Q[:, 28:, 25:28] = model.cross[:,None,None]*np.eye(3)
    Q[:, 28:, 28:] = model.variance[:,None,None]*np.eye(3)
    m = np.zeros((n,31))
    model.offset = a[:,None]*model.offset+s["impulse"]
    m[:,28:] = model.offset
'''+s[b:]
p.write_text(s)
PY

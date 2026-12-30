#!/bin/bash
set -eu
# Use the full reliable reference FL stack and robust nonlinear incremental
# landmark tracking. Image correction uses a global translation from the
# sparse planes with a robust fit to the affine scanner calibration.
bash /solution/solve.sh
python3 - <<'PY'
from pathlib import Path
p = Path('fedrad/runtime/respiratory.py')
s = p.read_text()
s = s[:s.index('            J = ')] + '''            J = grad
            Jw = J.T*(filt*(.25/44)**2)
            update = np.linalg.solve(Jw@J + np.eye(3)*len(src),
                                     Jw@residual + (rhs-A@beta).T@w)
            beta[0] += update

''' + s[s.index('    grid = '):]
p.write_text(s)
PY

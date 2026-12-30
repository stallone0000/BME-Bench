#!/bin/bash
set -eu
# Same nonlinear acquisition likelihood, clock gauge, transient handling, cable
# inference, and trainer. Use a scalar random walk per physical coordinate.
bash /solution/solve.sh
python3 - <<'PY'
from pathlib import Path
p = Path("utils/calibration.py")
s = p.read_text()
start = s.index("    P = data['memory']")
end = s.index("\n\ndef templates",start)
s = s[:start]+"""    variance = data['memory'] + np.square(data['load']).sum(1) + data['sd']**2
    return center,np.diag(1/variance)
""" + s[end:]
p.write_text(s.replace("cov.ravel()", "np.diag(cov).copy()"))
PY

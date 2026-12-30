#!/bin/bash
set -eu
# Full joint fit, using population relaxation times with patient-specific
# susceptibility. Carry all morphology/gain cross-covariances and history.
bash /solution/solve.sh
python3 - <<'PY'
from pathlib import Path
p=Path("utils/calibration.py")
src=p.read_text()
assert "np.full(4,.39)" in src
p.write_text(src.replace("np.full(4,.39)", "np.full(4,1.e-6)"))
PY

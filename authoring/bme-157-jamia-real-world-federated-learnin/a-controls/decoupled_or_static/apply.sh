#!/bin/bash
set -eu
# Fit the sparse planes and displacements independently per phase,
# treating the previous phase as an approximate breath hold.
bash /solution/solve.sh
python3 - <<'PYTHON'
from pathlib import Path
p=Path("fedrad/runtime/respiratory.py")
s=p.read_text()
a=s.index("    prior = ")
b=s.index("    lam = ",a)
p.write_text(s[:a]+"    rhs = dst - src\n"+s[b:])
PYTHON

#!/bin/bash
# Refresh soft packet assignments at each gain update. Use a preliminary
# spatial sweep to resolve the wiring polarity, then smooth tissue at fixed
# registration until the next gain update.
set -eu
bash /solution/solve.sh
python3 - <<'PY'
from pathlib import Path
path = Path("inverse.py")
s = path.read_text()
old = '        ev = register.observe(prior).reshape(n, 5, 3, -1)'
assert s.count(old) == 1
path.write_text(s.replace(old, '''        if step in (0, 1, 2, 5):
            ev = register.observe(prior).reshape(n, 5, 3, -1)'''))
PY

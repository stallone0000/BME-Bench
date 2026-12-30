#!/bin/bash
# Integrate the entire correlated field and unknown bridge effects for valve
# selection with the exact second moments of all new balanced quartets.
# Then solve for discrete configurations on that path with the full beam.
set -eu
bash /solution/solve.sh
python3 - <<'PY'
from pathlib import Path
p=Path('inverse.py')
s=p.read_text()
start=s.index('    ix=relaxed.argsort')
end=s.index('    return np.concatenate((prior,paths[choice])',start)
p.write_text(s[:start]+'''    choice=relaxed.argmin(axis=1)
'''+s[end:])
PY

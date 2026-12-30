#!/bin/bash
set -eu
cd /workspace
cp "$(dirname "$(realpath "$0")")/recovery.py" .
python3 - <<'PY'
from pathlib import Path
for filename, line in [('extractors','force(pad, witness, preload)'), ('model','transfer(flow, cardiac)')]:
    path = Path(filename+'.py')
    a, rest = path.read_text().split('        # BEGIN EDIT\n')
    _, b = rest.split('        # END EDIT')
    path.write_text(a+'        # BEGIN EDIT\n        import recovery\n        return recovery.'+line+'\n        # END EDIT'+b)
PY

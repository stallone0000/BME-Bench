#!/bin/bash
set -eu
cd /workspace
python3 - "$(dirname "$(realpath "$0")")" <<'PY'
import sys
from pathlib import Path
for name in ('decoder', 'ODE_solver'):
    path = Path('nets',name+'.py')
    marker = '        # EDIT BELOW\n'
    prefix = path.read_text().split(marker)[0]+marker
    path.write_text(prefix+(Path(sys.argv[1])/(name+'.inc')).read_text())
PY

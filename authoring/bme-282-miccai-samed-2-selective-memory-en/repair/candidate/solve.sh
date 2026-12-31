#!/bin/bash
set -eu
cd /workspace
python3 - "$(dirname "$(realpath "$0")")" <<'PY'
from pathlib import Path
import sys
for k in ['adapter','bank']:
    path = Path(k+'.py')
    prefix, rest = path.read_text().split('# BEGIN EDIT\n')
    suffix = rest.split('# END EDIT\n')[1]
    patch = (Path(sys.argv[1])/(k+'.inc')).read_text()
    path.write_text(prefix+'# BEGIN EDIT\n'+patch+'\n# END EDIT\n'+suffix)
PY

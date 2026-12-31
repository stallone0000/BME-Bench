#!/bin/bash
set -eu
location=$(dirname "$(realpath "$0")")
cd /workspace
python3 - "$location" <<'PY'
from pathlib import Path
import sys
for name in ('spatial', 'codec'):
    dst = Path(name+'.py')
    prefix, _, tail = dst.read_text().partition('    # BEGIN EDIT\n')
    body = (Path(sys.argv[1])/(name+'.inc')).read_text()
    dst.write_text(prefix+'    # BEGIN EDIT\n'+body+'    # END EDIT\n')
PY
cp "$location"/standalone.py /workspace/

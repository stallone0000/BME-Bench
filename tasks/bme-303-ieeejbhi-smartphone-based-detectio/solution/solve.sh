#!/bin/bash
set -eu
cd /workspace
here=$(dirname "$(realpath "$0")")
python3 - "$here" <<'PY'
import sys
from pathlib import Path
for file, method in [('util/dataset.py','recover'), ('models/ast_ftms.py','estimate')]:
    path = Path(file)
    prefix = path.read_text().split('    def '+method+'(')[0]
    path.write_text(prefix+Path(sys.argv[1],method+'.txt').read_text())
PY

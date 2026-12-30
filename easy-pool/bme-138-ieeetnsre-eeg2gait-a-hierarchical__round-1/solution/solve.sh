#!/bin/bash
set -euo pipefail
src="$(dirname "$(realpath "$0")")"
cd /workspace
python3 - "$src" <<'PY'
from pathlib import Path
import sys,textwrap
for file,name in [('graph','restore'),('trajectory','decode')]:
    path=Path(file+'.py')
    front,tail=path.read_text().split('        # BEGIN EDIT\n')
    tail=tail.split('        # END EDIT')[1]
    body=(Path(sys.argv[1])/(name+'.py')).read_text()
    path.write_text(front+'        # BEGIN EDIT\n'+textwrap.indent(body,'        ')+'        # END EDIT'+tail)
PY

#!/bin/bash
set -eu
cd /workspace
python3 - "$(dirname "$(realpath "$0")")" <<'PY'
import sys
from pathlib import Path
for filename, part in [('utils/util.py','features.py'),('trainer.py','update.py')]:
    p = Path(filename)
    pre, tail = p.read_text().split('# BEGIN EDIT\n')
    post = tail.split('# END EDIT\n')[1]
    p.write_text(pre+'# BEGIN EDIT\n'+(Path(sys.argv[1])/part).read_text().rstrip()+'\n# END EDIT\n'+post)
PY

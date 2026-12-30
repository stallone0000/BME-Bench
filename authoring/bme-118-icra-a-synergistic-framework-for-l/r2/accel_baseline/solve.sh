#!/bin/bash
set -eu
cd /workspace
python3 - <<'PY'
from pathlib import Path
for name, hook in [('cosserat','observe'),('control_node','advance')]:
    src = Path('wbc')/(name+'.py')
    src.write_text(src.read_text().split('    def '+hook+'(')[0] +
                   Path('/solution/'+name+'.inc').read_text())
PY

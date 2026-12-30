#!/bin/bash
set -eu
here=$(dirname "$(realpath "$0")")
cd /workspace
cp "$here/reconstruction.py" .
python3 - <<'PY'
from pathlib import Path
for name, function, args in [('spatial','measure','self, rgb, reference, response, lag'),
                             ('pulse','estimate','self, traces, gain, lag')]:
    path = Path(name+'.py')
    code = path.read_text()
    a,b = '        # BEGIN SUBMISSION\n', '        # END SUBMISSION\n'
    path.write_text(code.split(a)[0]+a+f'        from reconstruction import {function}\n        return {function}({args})\n'+b+code.split(b)[1])
PY

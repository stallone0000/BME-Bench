#!/bin/bash
set -eu
here=$(dirname "$(realpath "$0")")
cd /workspace
cp "$here"/independent.py .
python3 - <<'PY'
from pathlib import Path
for name,body in [('spatial','from independent import predict\n        return predict(rgb, reference, response, lag)'),
                  ('pulse','return traces[:,0,0].copy()')]:
    path = Path(name+'.py')
    code = path.read_text()
    a,b = '        # BEGIN SUBMISSION\n', '        # END SUBMISSION\n'
    path.write_text(code.split(a)[0]+a+'        '+body+'\n'+b+code.split(b)[1])
PY

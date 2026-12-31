#!/bin/bash
set -eu
cd /workspace
python3 - <<'PY'
from pathlib import Path
for path, name in [('EchoViewAggregator.py','echo'),('processing.py','ecg')]:
    file = Path(path)
    text = file.read_text()
    key = '        raise NotImplementedError' if name == 'echo' else '    raise NotImplementedError'
    file.write_text(text.replace(key,Path('/solution/'+name+'.inc').read_text()))
PY

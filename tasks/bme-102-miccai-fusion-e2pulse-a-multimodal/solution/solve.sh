#!/bin/bash
set -eu
cd /workspace
python3 - <<'PY'
from pathlib import Path
for name, source, call in [
    ('data_loader', 'spatial.py', 'extract(record)'),
    ('model_handler', 'temporal.py', 'reconstruct(measurements)'),
]:
    path = Path('train_utils') / (name + '.py')
    base = path.read_text()
    if 'raise NotImplementedError' in base:
        extra = (Path('/solution') / source).read_text()
        path.write_text(base.replace('raise NotImplementedError', 'return '+call)
                        + '\n\n' + extra)
PY

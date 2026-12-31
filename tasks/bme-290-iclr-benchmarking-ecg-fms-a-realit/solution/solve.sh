#!/bin/bash
set -eu
here=$(dirname "$(realpath "$0")")
cd /workspace
python3 - "$here" <<'PY'
from pathlib import Path
import sys
for name, fragment in [('time_series_dataset_transforms','vector'),('time_series_dataset','beats')]:
    f=Path('clinical_ts/data')/(name+'.py')
    s=f.read_text()
    body=(Path(sys.argv[1])/(fragment+'.inc')).read_text()
    f.write_text(s.replace('        raise NotImplementedError\n',body))
PY

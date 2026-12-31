#!/bin/bash
set -eu
dir="$(dirname "$(realpath "$0")")"
cd /workspace
python3 - "$dir" <<'PY'
from pathlib import Path
import sys
p = Path('model.py')
src = p.read_text().splitlines(True)
for i,name in enumerate(('restore','calibrate')):
    start=next(j for j,line in enumerate(src) if line.startswith('    def '+name+'('))+1
    end=next(j for j in range(start,len(src)) if src[j].startswith('    def forward'))
    src[start:end]=[(Path(sys.argv[1])/(name+'.inc')).read_text()+'\n']
p.write_text(''.join(src))
PY

#!/bin/bash
set -eu
cd "$(dirname "$0")"
id=$(basename "$PWD")
cd "../../tasks/$id"
python3 - <<'PY'
from pathlib import Path
import hashlib
with open('tests/frozen','w') as f:
    for name in ['fusion.py','branches.py','engine.py','memory.py']:
        b=Path('environment',name).read_bytes().split(b'    # Extension\n')[0]
        print(hashlib.sha256(b).hexdigest(),name,file=f)
PY
docker build --network=none -t "bmebench-a-$id:dev" environment

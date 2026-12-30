#!/bin/bash
set -eu
cd "$T"
cp "$A/bank.f32" environment/
python3 - <<'PY'
from pathlib import Path
import hashlib,json
root=Path('environment')
h={str(p.relative_to(root)):hashlib.sha256(p.read_bytes().split(b'    # Extension point\n')[0]).hexdigest() for p in sorted(root.rglob('*')) if p.suffix in ('.py','.f32')}
Path('tests/frozen.json').write_text(json.dumps(h,indent=2)+'\n')
PY
docker build --network none -t "$IMG" environment

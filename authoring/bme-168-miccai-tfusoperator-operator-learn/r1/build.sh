#!/bin/bash
set -eu
cd "$(dirname "$0")"
T=../../../tasks/bme-168-miccai-tfusoperator-operator-learn
python3 - "$T" <<'PY'
import hashlib, re, sys
from pathlib import Path
t=Path(sys.argv[1])
p=t/'tests/verify.py'
s=p.read_text()
for name in ('CONTRACT.md','run.py','smoke.py'):
    d=hashlib.sha256((t/'environment'/name).read_bytes()).hexdigest()
    s=re.sub('"'+re.escape(name)+'": "[a-f0-9]{64}"',f'"{name}": "{d}"',s)
p.write_text(s)
PY
docker build --network none -t bmebench-a-bme-168-miccai-tfusoperator-operator-learn:r1 "$T/environment"

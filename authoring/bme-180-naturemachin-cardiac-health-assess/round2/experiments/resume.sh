#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$(realpath ..)
id=$(basename "$a")
d=$(realpath "$a/../../tasks/$id")
cp -r frozen/tests confirmation
python3 - <<'PY'
from pathlib import Path
import secrets,re
p=Path('confirmation/generator.py')
seed=secrets.randbits(32)
p.write_text(re.sub('BASE_SEED = [0-9]+',f'BASE_SEED = {seed}',p.read_text()))
print(seed)
PY
date -u >> locked.time
docker build -t "bmebench-a-$id:r2" "$d/environment" >build.log 2>&1

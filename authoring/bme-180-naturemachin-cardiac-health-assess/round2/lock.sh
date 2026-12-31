#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a=$(realpath ..)
id=$(basename "$a")
d=$(realpath "$a/../../tasks/$id")
cp "$d/solution/estimator.py" ../a-controls/standalone_bypass/
mkdir frozen
cp -r "$d"/* frozen/
(cd frozen; find . -type f |LC_ALL=C sort|xargs sha256sum) > locked.sha256
(cd frozen; sha256sum instruction.md task.toml $(find environment -type f |LC_ALL=C sort)) > public.sha256
date -u > locked.time
cp -r frozen/tests confirmation
python3 - <<'PY'
from pathlib import Path
import secrets,re
p=Path('confirmation/generator.py')
seed=(secrets.randbits(32),secrets.randbits(32))
p.write_text(re.sub('BASE_SEEDS = .*',f'BASE_SEEDS = {seed}',p.read_text()))
print(seed)
PY
date -u >> locked.time
docker build -t "bmebench-a-$id:r2" "$d/environment" >build.log 2>&1

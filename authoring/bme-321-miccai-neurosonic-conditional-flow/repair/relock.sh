#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a="$(cd .. && pwd)"
t="$(dirname "$(dirname "$a")")/tasks/${a##*/}"
sha256sum -c locked.sha256
mkdir calibration-runs
mv {dev1,dev2,regression,fresh1,fresh2,stress1,stress2,nop,standalone_bypass,strong_competent_baseline,robust_projected,decoupled_or_static}.{json,log} fresh.seed locked.sha256 calibration-runs/
cd "$t"
python3 - <<'PY'
from pathlib import Path
for path in ['environment/CONTRACT.md','tests/metrics.py']:
 p=Path(path)
 s=p.read_text()
 for old,new in [('0.056','0.0585'),('0.1105','0.126'),('0.058 ','0.060 '),('0.0189','0.0234')]:
  if path.endswith('.py'):
   old,new=old.strip()+',',new.strip()+','
  assert s.count(old)==1
  s=s.replace(old,new)
 p.write_text(s)
PY
docker build --network=none -t "bmebench-a-${a##*/}:dev" environment > "$a/repair/build.log" 2>&1
cd "$a"; python3 audit.py; sha256sum "$t"/solution/* "$t"/environment/CONTRACT.md "$t"/tests/* > repair/locked.sha256
python3 -c 'import secrets;print(*(secrets.randbits(31) for i in range(3)))' >repair/fresh.seed
cat repair/fresh.seed

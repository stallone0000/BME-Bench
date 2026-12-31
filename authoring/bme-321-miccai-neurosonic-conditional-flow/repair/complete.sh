#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
a="$(cd .. && pwd)"
t="$(dirname "$(dirname "$a")")/tasks/${a##*/}"
sha256sum -c locked.sha256
python3 - <<'PY'
from summary import read,recs
for s in ['dev','fresh','stress','holdout','extraA','extraB','extraC']:
 a,b=read(s+'1'),read(s+'2')
 assert a['reward']==b['reward']==1 and recs(a)==recs(b)
PY
mkdir extended
mv {dev1,dev2,regression,fresh1,fresh2,stress1,stress2,extraA1,extraA2,extraB1,extraB2,extraC1,extraC2,holdout1,holdout2,nop,standalone_bypass,strong_competent_baseline,robust_projected,decoupled_or_static}.{json,log} fresh.seed extra.seed locked.sha256 extended/
cd "$t"
sed -i -e 's/0\.0123/0.0118/' -e 's/0\.060/0.0665/' tests/metrics.py environment/CONTRACT.md
docker build --network=none -t "bmebench-a-${a##*/}:dev" environment > "$a/repair/build.log" 2>&1
cd "$a"; python3 audit.py; sha256sum "$t"/solution/* "$t"/environment/CONTRACT.md "$t"/tests/* > repair/locked.sha256
python3 -c 'import secrets;print(*(secrets.randbits(31) for i in range(3)))' >repair/fresh.seed
cat repair/fresh.seed

#!/bin/bash
set -eu
a=$(cd "$(dirname "$0")" && pwd)
id=${a##*/}
t="$a/../../tasks/$id"
cd "$t"
cp "$a/measure/verify.py" tests/verify.py
python3 - "$@" <<'PY'
import sys,re
from pathlib import Path
mean,peak=sys.argv[1:6],sys.argv[6:]
assert len(peak)==len(mean)==5
p=Path('tests/verify.py')
s=p.read_text()
for k,vals in (('LIMIT',mean),('WORST',peak)):
    s=re.sub('^'+k+'=.*',k+'=['+','.join(vals)+']',s,flags=re.M)
p.write_text(s)
p=Path('environment/CONTRACT.md')
lines=p.read_text().splitlines()
j=lines.index('|---|---|---:|---:|')+1
for i,(m,w) in enumerate(zip(mean,peak)):
    lines[j+i]='|'.join(lines[j+i].split('|')[:3])+f'| {m} | {w} |'
p.write_text('\n'.join(lines)+'\n')
PY
python3 -B "$a/scoring_checks.py"
python3 -B "$a/audit.py"
docker build -t bmebench-a-$id:dev environment >"$a/build" 2>&1

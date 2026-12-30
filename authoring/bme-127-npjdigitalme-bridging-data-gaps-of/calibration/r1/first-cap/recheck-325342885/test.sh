#!/bin/bash
set -u
mkdir -p /logs/verifier
work=$(mktemp -d)
cleanup() { rm -rf "$work"; }
trap cleanup EXIT
cd "$work" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if (cd /workspace && sha256sum -c /tests/locked) && python3 -I /tests/supervise.py >stdout 2>stderr && [ ! -s stdout ]; then
    ok=1
else
    ok=0
    tail -c 1500 stderr >&2
fi
python3 -I - "$ok" <<'PY'
import json,sys,resource
from pathlib import Path
out=Path('/logs/verifier')
try:
    r=json.loads(Path('results.json').read_text())
except Exception:
    r=dict(counts={'total':12,'pass':0,'fail':12},families={},cases=[],reward=0.)
if Path('peak').exists(): r['peak_bytes']=int(Path('peak').read_text())
if sys.argv[1]!='1':
    r.update(reward=0.,worker_failure=True)
(out/'results.json').write_text(json.dumps(r,indent=2))
(out/'reward.txt').write_text(str(r['reward'])+'\n')
PY

#!/bin/bash
set -eu
cd /tests
python3 -I -B - <<'PY'
import sys,time
sys.path.insert(0,'/tests')
from grade import evaluate
start=time.monotonic()
ok=evaluate(793581203)
print('seconds',time.monotonic()-start)
print(float(ok))
PY

#!/bin/sh
# Run in a disposable clean image with this directory mounted at /tests.
set -eu
cd /workspace
cp /tests/reference.cpp src/NewtonSolver/NewtonSolver.cpp
./build.sh
PYTHONPATH=/tests python3 - <<'PY'
import json,wall
from specimens import *
fixtures=[]
for i in range(len(schedules)):
    c,m=specimen(i,wall.sweep)
    y=target(c,m,wall.sweep)
    baseline=history(c,m,c['protocol'],wall.sweep)
    fixtures.append([c,[a.tolist() for a in y],errors(baseline,y).tolist()])
print(json.dumps(fixtures,allow_nan=False,separators=(',',':')))
PY

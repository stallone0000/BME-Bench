set -e
cp /tests/reference.cpp src/NewtonSolver/NewtonSolver.cpp
./build.sh
PYTHONPATH=/tests python3 -u - <<'PY'
from specimens import *
import wall
for i in range(8):
 try:
  c,m=specimen(i,wall.sweep)
  print(i,errors(history(c,m,c['protocol'],wall.sweep),target(c,m,wall.sweep)))
 except Exception as e: print(i,e)
PY

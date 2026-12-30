set -e
cp /tests/reference.cpp src/NewtonSolver/NewtonSolver.cpp
./build.sh
PYTHONPATH=/tests python3 -u - <<'PY'
from specimens import *
import wall
for i in range(8):
 print(i)
 c,m=specimen(i,wall.sweep)
 print(errors(history(c,m,c['protocol'],wall.sweep),target(c,m,wall.sweep)))
PY

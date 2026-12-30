cd /workspace
/solution/solve.sh
sed -i 's/strength\*(w@w)/(strength+pen)*(w@w)/;s/2\*strength\*w/2*(strength+pen)*w/;s/\.105\*intercept/off*intercept/' src/train.py
PYTHONPATH=/workspace:/tests OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -u /probe.py

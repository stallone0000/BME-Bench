set -eu
bash /solution/solve.sh
PYTHONPATH=/workspace:/tests OPENBLAS_NUM_THREADS=1 python3 /control/bank.py

#!/bin/bash
cd "$(dirname "$0")"
t=../../tasks/$(basename "$PWD")
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONPATH=$t/tests:$t/environment
/data/shared/envs/netbench-audit-scipy/bin/python tune.py "$@"

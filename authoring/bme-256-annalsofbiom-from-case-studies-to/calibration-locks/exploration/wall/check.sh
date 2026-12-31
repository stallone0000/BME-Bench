#!/bin/bash
cd "$(dirname "$0")"
t=../../../tasks/$(basename "$(dirname "$PWD")")
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=$t/tests:$t/environment
for m in ref strong; do
if [[ $m == strong ]]; then cp ../a-controls/strong_competent_baseline.py utils_registered.py; else cp ../utils_registered.py .; fi
/data/shared/envs/netbench-audit-scipy/bin/python tune.py 12 8 16931 > $m
done

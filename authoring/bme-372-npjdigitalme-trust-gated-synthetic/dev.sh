#!/bin/bash
cd "$(dirname "$0")"
t=../../tasks/$(basename "$PWD")
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$t/environment:$t/tests
/data/shared/envs/netbench-audit-scipy/bin/python dev.py "$@"

#!/bin/bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 /data/shared/envs/netbench-audit-scipy/bin/python -B "$(dirname "$0")"/testfront.py "$@"

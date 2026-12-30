#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /workspace
scratch=$(mktemp -d)
cleanup() { rm -rf -- "$scratch"; }
trap cleanup EXIT
export TMPDIR="$scratch" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0
python3 -IB /tests/watch.py

#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /tests
work=$(mktemp -d)
cleanup() { rm -rf -- "$work"; }
trap cleanup EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
printf '0.0\n' > /logs/verifier/reward.txt
python3 verify.py "$work"

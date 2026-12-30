#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export PATH=/usr/local/bin:/usr/bin:/bin
unset PYTHONPATH PYTHONHOME
scratch=$(mktemp -d /tmp/verify.XXXXXXXX)
cleanup(){ rm -rf "$scratch"; }
trap cleanup EXIT
echo 0.0 > reward.txt
python3 -IB /tests/judge.py --fallback
if ! timeout -k 2 550 python3 -IB /tests/judge.py "$scratch"; then
  echo 0.0 > reward.txt
  python3 -IB /tests/judge.py --fallback
fi

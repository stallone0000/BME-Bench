#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
fallback(){
  echo 0.0 > reward.txt
  python3 -IB /tests/judge.py --fallback
}
fallback
scratch=$(mktemp -d)
cleanup(){ rm -rf "$scratch"; }
trap cleanup EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
timeout -k 2 550 python3 -IB /tests/judge.py "$scratch" || fallback

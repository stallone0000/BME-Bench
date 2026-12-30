#!/bin/bash
set -eu
umask 022
cd /
mkdir -p /logs/verifier
tmp=$(mktemp -d)
cleanup() { rm -rf "$tmp"; }
trap cleanup EXIT
chmod 711 "$tmp"
chmod 700 /tests /logs/verifier /workspace
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 -IB /tests/watch.py "$tmp"

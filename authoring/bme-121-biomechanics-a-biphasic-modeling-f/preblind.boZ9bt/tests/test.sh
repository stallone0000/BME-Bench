#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /tests
chmod 700 /tests /logs/verifier
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH=/usr/local/bin:/usr/bin:/bin
unset PYTHONPATH PYTHONHOME LD_PRELOAD LD_LIBRARY_PATH CPATH CPLUS_INCLUDE_PATH LIBRARY_PATH
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"harness":false},"cases":[{"name":"harness","pass":false}]}' >/logs/verifier/results.json
tmp=$(mktemp -d)
cleanup(){ rm -rf -- "$tmp"; }
trap cleanup EXIT
chmod 711 "$tmp"
timeout -k 3 575 python3 -IB -c 'import sys; sys.path.insert(0,"/tests"); import grade' "$tmp" || echo 'Verifier stopped'

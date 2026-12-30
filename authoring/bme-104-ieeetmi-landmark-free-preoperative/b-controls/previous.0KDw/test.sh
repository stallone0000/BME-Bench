#!/bin/bash
set -eu
umask 022
export PATH=/usr/bin:/bin OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
unset PYTHONPATH PYTHONHOME
cd /
mkdir -p /logs/verifier
chmod 700 /tests /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":{"total":1,"pass":0,"fail":1}},"cases":[{"name":"verifier","pass":false}]}' > /logs/verifier/results.json
root=$(mktemp -d /tmp/replay.XXXXXXXX)
cleanup() { rm -rf -- "$root"; }
trap cleanup EXIT
chmod 755 "$root"
python3 -IB /tests/grade.py "$root" || exit 0

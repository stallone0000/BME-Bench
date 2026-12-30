#!/bin/bash
set -eu
export PATH=/usr/local/bin:/usr/bin:/bin
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 > reward.txt
echo '{"counts":{"total":12,"pass":0,"fail":12},"families":{},"cases":[],"error":"verifier interrupted"}' > results.json
tmp=$(mktemp -d)
cleanup(){ rm -rf "$tmp"; }
trap cleanup EXIT
cd /workspace
env -i PATH="$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TMPDIR="$tmp" timeout 570 python3 -B -I /tests/verify.py "$tmp" || exit 0

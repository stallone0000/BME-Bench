#!/bin/bash
set -eu
cd /tests
mkdir -p /logs/verifier
out=/logs/verifier
echo 0.0 > "$out/reward.txt"
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"execution","pass":false,"error":"timeout or abnormal termination"}]}' > "$out/results.json"
scratch=$(mktemp -d)
cleanup() {
    if [ -f "$scratch/pid" ]; then
        kill -KILL -- "-$(cat "$scratch/pid")" 2>/dev/null || true
    fi
    rm -rf "$scratch"
}
trap cleanup EXIT
chmod 700 /tests "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout -k 3 570 /usr/bin/python3 -I -B /tests/verify.py "$scratch" || true
chmod 755 "$out" /tests

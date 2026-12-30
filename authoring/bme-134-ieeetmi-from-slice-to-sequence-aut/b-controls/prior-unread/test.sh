#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
echo '{"counts":{"total":96,"pass":0,"fail":96},"families":{"execution":{"passed":false}},"cases":[{"error":"incomplete verification"}]}' > /logs/verifier/results.json
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
cd /tests
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
timeout -k 4 565 python3 -I -B -c 'import sys; sys.path.insert(0,"/tests"); import grade; grade.main(grade.Path(sys.argv[1]))' "$tmp" || echo 'Verification failed'

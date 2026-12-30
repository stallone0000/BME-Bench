#!/bin/bash
set -eu
mkdir -p /logs/verifier
fallback() {
  echo 0.0 > /logs/verifier/reward.txt
  echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"system":{"total":1,"passed":0}},"cases":[{"name":"verifier","passed":false,"errors":["abnormal termination"]}]}' > /logs/verifier/results.json
}
fallback
work=$(mktemp -d)
cleanup() { rm -rf -- "$work"; }
trap cleanup EXIT
cd "$work"
chmod 711 .
mkdir output
chown 65534:65534 output
cp /tests/worker.py .
chmod 644 worker.py
# Harbor copies tests into the container. Manual read-only mounts may already be locked.
chmod 700 /tests 2>/dev/null || true
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout -k 3 590 python3 -IB /tests/verify.py || fallback

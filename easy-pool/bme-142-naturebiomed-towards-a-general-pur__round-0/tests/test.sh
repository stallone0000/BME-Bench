#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
TMP_WORKDIR="$(mktemp -d /tmp/bme142_verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORKDIR"
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/verify.py \
    --workspace /workspace \
    --workdir "$TMP_WORKDIR" \
    --out-json /logs/verifier/results.json \
    --out-reward /logs/verifier/reward.txt
RC=$?

if [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [ ! -f /logs/verifier/results.json ]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"verifier":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"verifier","name":"crash","passed":false,"detail":"rc=%s"}]}\n' "$RC" > /logs/verifier/results.json
fi

exit 0

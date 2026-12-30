#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

TMP_WORK="$(mktemp -d /tmp/bme_verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export TMPDIR="$TMP_WORK"

rm -f /logs/verifier/results.json
printf "0.0\n" > /logs/verifier/reward.txt
python3 /tests/verify.py
rc=$?

if [[ "$rc" != 0 || ! -f /logs/verifier/reward.txt || ! -f /logs/verifier/results.json ]]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"verifier_runtime":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"verifier_runtime","name":"driver","status":"fail","detail":"verify.py exited with rc=%d without writing outputs"}]}\n' "$rc" > /logs/verifier/results.json
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0

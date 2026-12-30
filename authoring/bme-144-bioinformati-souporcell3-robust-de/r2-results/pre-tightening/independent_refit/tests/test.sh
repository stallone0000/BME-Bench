#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
printf '0.0\n' > /logs/verifier/reward.txt

WORK_TMP="$(mktemp -d /tmp/bme144_test_XXXXXX)"
cleanup() {
    rm -rf "${WORK_TMP}"
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${WORK_TMP}"

python3 /tests/verify.py || true

if [ ! -f /logs/verifier/reward.txt ]; then
    printf '0.0\n' > /logs/verifier/reward.txt
fi
if [ ! -f /logs/verifier/results.json ]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"fatal":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"fatal","id":"missing_results","pass":false,"detail":"verify.py exited without writing results.json"}]}\n' > /logs/verifier/results.json
fi
exit 0

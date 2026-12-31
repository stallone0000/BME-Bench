#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_WORK_DIR="$(mktemp -d /tmp/bme288_harness.XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK_DIR"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export VERIFIER_LOG_DIR="/logs/verifier"

python3 /tests/verify_suite.py >"$TMP_WORK_DIR/verifier.stdout" 2>"$TMP_WORK_DIR/verifier.stderr"
RC=$?

if [[ $RC -ne 0 ]] || [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    ERR_TAIL="$(tail -c 800 "$TMP_WORK_DIR/verifier.stderr" 2>/dev/null | tr '\n' ' ' | sed 's/"/\\"/g')"
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"harness":{"total":1,"pass":0,"fail":1}},"cases":[{"name":"verifier_execution","family":"harness","pass":false,"info":{"rc":%d,"stderr":"%s"}}]}\n' "$RC" "$ERR_TAIL" > /logs/verifier/results.json
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0

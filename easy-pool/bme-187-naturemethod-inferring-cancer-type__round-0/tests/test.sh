#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMPDIR_VERIFIER="$(mktemp -d /tmp/bme187_verify.XXXXXX)"
cleanup() {
    rm -rf "$TMPDIR_VERIFIER"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/grader.py "$TMPDIR_VERIFIER"
rc=$?

if [[ $rc -ne 0 ]] || [[ ! -f /logs/verifier/reward.txt ]]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"grader_crash":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"grader_crash","name":"unexpected_exit","passed":false,"detail":{"returncode":%d}}]}\n' "$rc" > /logs/verifier/results.json
    printf '0.0\n' > /logs/verifier/reward.txt
fi
exit 0

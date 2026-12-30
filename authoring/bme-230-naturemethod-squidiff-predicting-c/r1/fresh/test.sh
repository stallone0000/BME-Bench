#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
rm -f /logs/verifier/{reward.txt,results.json}

TMPDIR_VERIFIER="$(mktemp -d /tmp/verifier.XXXXXX)"
cleanup() {
    rm -rf "$TMPDIR_VERIFIER"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/grader.py "$TMPDIR_VERIFIER"
RC=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    echo "0.0" > /logs/verifier/reward.txt
    printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"grader":{"total":1,"pass":0,"fail":1}},"cases":[{"id":"grader_crash","family":"grader","passed":false,"detail":"grader exited rc=%d without report"}]}\n' "$RC" > /logs/verifier/results.json
fi

exit 0

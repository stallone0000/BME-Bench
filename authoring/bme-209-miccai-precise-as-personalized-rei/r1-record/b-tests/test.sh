#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
VERIFIER_TMPDIR="$(mktemp -d /tmp/bme_verifier.XXXXXX)"
export VERIFIER_TMPDIR

cleanup() {
    rm -rf "${VERIFIER_TMPDIR}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/run_verifier.py
rc=$?

if [[ $rc -ne 0 ]] || [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    printf '0.0\n' > /logs/verifier/reward.txt
    if [[ ! -f /logs/verifier/results.json ]]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"verifier_crash":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"verifier_crash","name":"runner_exit","pass":false,"detail":{"returncode":%d}}]}\n' "$rc" > /logs/verifier/results.json
    fi
fi

exit 0

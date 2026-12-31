#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_WORK="$(mktemp -d /tmp/bme300_verify_XXXXXX)"
cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

export OMP_WAIT_POLICY=PASSIVE
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMP_WORK}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

timeout --signal=TERM --kill-after=10 560 python3 "${SCRIPT_DIR}/grade.py"
RC=$?

if [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"id": "verifier_execution", "family": "verifier_runtime", "passed": false, "detail": "grader exited with rc=${RC} without emitting results"}]
}
EOF
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0

#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_WORK_DIR="$(mktemp -d /tmp/bme-verify-XXXXXX)"
cleanup() {
    rm -rf "${TMP_WORK_DIR}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMP_WORK_DIR}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

set +e
python3 "${SCRIPT_DIR}/verify.py"
RC=$?
set -e

if [ ! -f /logs/verifier/results.json ] || [ ! -f /logs/verifier/reward.txt ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"grader_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "verifier_execution", "family": "grader_runtime", "passed": false, "detail": "Verifier exited abnormally with code ${RC}"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0

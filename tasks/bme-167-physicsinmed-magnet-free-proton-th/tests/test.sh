#!/usr/bin/env bash
set -u -o pipefail

mkdir -p /logs/verifier

TMP_WORK="$(mktemp -d /tmp/bme167-test.XXXXXX)"
cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMP_WORK}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

set +e
python3 "${SCRIPT_DIR}/verifier.py"
RC=$?
set -e

if [ "${RC}" -ne 0 ] || [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "verifier_runtime", "name": "verifier_execution", "passed": false, "details": {"exit_code": ${RC}}}]
}
EOF
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0

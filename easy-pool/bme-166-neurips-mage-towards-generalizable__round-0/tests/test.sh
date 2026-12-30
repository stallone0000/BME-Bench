#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0

LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"
TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP_WORK="$(mktemp -d /tmp/bme166_testsh.XXXXXX)"

cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

mkdir -p "$LOG_DIR"

python3 "$TESTS_DIR/hidden_grader.py" >"$LOG_DIR/grader.stdout" 2>"$LOG_DIR/grader.stderr"
rc=$?

if [[ ! -f "$LOG_DIR/reward.txt" ]]; then
    cat >"$LOG_DIR/results.json" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"F7_integrity_system": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "grader_crash", "family": "F7_integrity_system", "passed": false, "details": {"exit_code": $rc}}]
}
EOF
    printf '0.0\n' >"$LOG_DIR/reward.txt"
fi

exit 0

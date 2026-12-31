#!/usr/bin/env bash
set -uo pipefail

LOG_DIR="/logs/verifier"
TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"

mkdir -p "$LOG_DIR"

TMP_RUN_DIR="$(mktemp -d /tmp/bme_testsh_XXXXXX)"
cleanup() {
    rm -rf "$TMP_RUN_DIR"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

python3 "$TESTS_DIR/grader.py" "$WORKSPACE_DIR" "$TESTS_DIR" "$LOG_DIR"
status=$?

if [[ ! -f "$LOG_DIR/reward.txt" ]]; then
    echo "0.0" > "$LOG_DIR/reward.txt"
fi
if [[ ! -f "$LOG_DIR/results.json" ]]; then
    cat > "$LOG_DIR/results.json" <<EOF
{"status":"CRASHED","reward":0.0,"counts":{"total":1,"pass":0,"fail":1},"families":{},"cases":[{"name":"test_sh_wrapper","family":"integration","passed":false,"detail":"grader exited with status $status"}]}
EOF
fi

exit 0

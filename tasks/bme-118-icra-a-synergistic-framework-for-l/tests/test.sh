#!/usr/bin/env bash
set -uo pipefail

LOG_DIR="${EVAL_LOG_DIR:-/logs/verifier}"
TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$LOG_DIR"

cleanup() {
    # Ensure results.json and reward.txt always exist even on timeout/crash
    if [[ ! -f "$LOG_DIR/reward.txt" ]]; then
        printf "0.0\n" > "$LOG_DIR/reward.txt"
    fi
    if [[ ! -f "$LOG_DIR/results.json" ]]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"integration_contract":{"total":1,"pass":0,"fail":1}},"cases":[{"name":"verifier_guard","family":"integration_contract","passed":false,"details":{"error":"verifier timed out or terminated abnormally"}}]}\n' > "$LOG_DIR/results.json"
    fi
}
trap cleanup EXIT

# Protect hidden evaluator directory from unprivileged worker process
chmod 700 "$TESTS_DIR" 2>/dev/null || true

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

timeout -k 10 560 python3 "$TESTS_DIR/verify.py"
rc=$?

if [[ $rc -eq 124 || $rc -eq 137 ]]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"integration_contract":{"total":1,"pass":0,"fail":1}},"cases":[{"name":"verifier_timeout_560s","family":"integration_contract","passed":false,"details":{"rc":%d}}]}\n' "$rc" > "$LOG_DIR/results.json"
    printf "0.0\n" > "$LOG_DIR/reward.txt"
elif [[ ! -f "$LOG_DIR/reward.txt" ]]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"integration_contract":{"total":1,"pass":0,"fail":1}},"cases":[{"name":"verifier_crash","family":"integration_contract","passed":false,"details":{"rc":%d}}]}\n' "$rc" > "$LOG_DIR/results.json"
    printf "0.0\n" > "$LOG_DIR/reward.txt"
fi

exit 0

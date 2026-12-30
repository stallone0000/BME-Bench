#!/usr/bin/env bash
set -uo pipefail

LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

TMP_RUN="$(mktemp -d /tmp/bme_verifier.XXXXXX)"
cleanup() {
    rm -rf "$TMP_RUN" || true
    if [ ! -f "$LOG_DIR/reward.txt" ]; then
        printf '0.0\n' > "$LOG_DIR/reward.txt"
    fi
    if [ ! -f "$LOG_DIR/results.json" ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"Watchdog":{"total":1,"pass":0,"fail":1}},"cases":[{"id":"watchdog_or_crash","family":"Watchdog","passed":false,"detail":"Grader terminated before writing results"}]}\n' > "$LOG_DIR/results.json"
    fi
}
trap cleanup EXIT

timeout -k 10 980 python3 /tests/grade.py > "$TMP_RUN/grader.out" 2> "$TMP_RUN/grader.err"
rc=$?

if [ "$rc" -ne 0 ] && [ ! -f "$LOG_DIR/reward.txt" ]; then
    err_snip="$(tail -c 800 "$TMP_RUN/grader.err" 2>/dev/null | tr '\n' ' ' | sed 's/"/\\"/g')"
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"Watchdog":{"total":1,"pass":0,"fail":1}},"cases":[{"id":"grader_rc","family":"Watchdog","passed":false,"detail":"rc=%d %s"}]}\n' "$rc" "$err_snip" > "$LOG_DIR/results.json"
    printf '0.0\n' > "$LOG_DIR/reward.txt"
fi

exit 0

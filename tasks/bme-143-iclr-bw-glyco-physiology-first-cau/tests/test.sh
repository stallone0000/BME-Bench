#!/usr/bin/env bash
set -uo pipefail

LOG_DIR="/logs/verifier"
mkdir -p "$LOG_DIR"

SUB_DIR=""
RUN_CWD=""

cleanup() {
    if [ -n "$SUB_DIR" ] && [ -d "$SUB_DIR" ]; then
        chmod -R u+w "$SUB_DIR" 2>/dev/null || true
        rm -rf "$SUB_DIR" 2>/dev/null || true
    fi
    if [ -n "$RUN_CWD" ] && [ -d "$RUN_CWD" ]; then
        chmod -R u+w "$RUN_CWD" 2>/dev/null || true
        rm -rf "$RUN_CWD" 2>/dev/null || true
    fi
}
trap cleanup EXIT

write_failure() {
    local reason="$1"
    python3 - "$LOG_DIR" "$reason" << 'PY'
import json, sys
from pathlib import Path
log_dir = Path(sys.argv[1])
reason = sys.argv[2]
payload = {
    "counts": {"total": 1, "pass": 0, "fail": 1},
    "families": {"F00_harness": {"pass": 0, "fail": 1, "total": 1}},
    "cases": [{"name": "verifier_execution", "family": "F00_harness", "passed": False, "detail": reason}],
    "reward": 0.0,
}
(log_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
(log_dir / "reward.txt").write_text("0.0\n", encoding="utf-8")
PY
}

SUB_DIR="$(mktemp -d /tmp/bme_sub_XXXXXX)"
RUN_CWD="$(mktemp -d /tmp/bme_cwd_XXXXXX)"

for f in physiology.py observer.py controller.py; do
    if [ -f "/workspace/$f" ]; then
        cp "/workspace/$f" "$SUB_DIR/$f"
    fi
done

chmod 444 "$SUB_DIR"/*.py 2>/dev/null || true
chmod 555 "$SUB_DIR"
chmod 555 "$RUN_CWD"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

cd "$RUN_CWD"
timeout -k 10 570 python3 -I /tests/verify_suite.py "$SUB_DIR" "$LOG_DIR"
rc=$?

if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
    write_failure "Verification timed out after 570s (exit code $rc)"
elif [ "$rc" -ne 0 ]; then
    if [ ! -f "$LOG_DIR/reward.txt" ] || [ ! -f "$LOG_DIR/results.json" ]; then
        write_failure "Verifier exited abnormally with code $rc"
    fi
fi

if [ ! -f "$LOG_DIR/reward.txt" ] || [ ! -f "$LOG_DIR/results.json" ]; then
    write_failure "Verifier did not produce results.json and reward.txt"
fi

exit 0

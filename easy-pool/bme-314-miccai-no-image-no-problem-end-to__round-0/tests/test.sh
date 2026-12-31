#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_DIR="$(mktemp -d)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

RAW_JSON="$TMP_DIR/worker_results.json"
WORKER_LOG="$TMP_DIR/worker.log"

set +e
timeout -k 10 550 python3 /tests/grader_worker.py --output "$RAW_JSON" >"$WORKER_LOG" 2>&1
RC=$?
set -e

python3 - "$RAW_JSON" "$WORKER_LOG" "$RC" <<'PY'
import json
import sys
from pathlib import Path

raw_path = Path(sys.argv[1])
log_path = Path(sys.argv[2])
rc = int(sys.argv[3])
out_results = Path("/logs/verifier/results.json")
out_reward = Path("/logs/verifier/reward.txt")

log_tail = ""
if log_path.is_file():
    text = log_path.read_text(encoding="utf-8", errors="replace")
    log_tail = text[-4000:]

data = None
if raw_path.is_file():
    try:
        data = json.loads(raw_path.read_text(encoding="utf-8"))
    except Exception:
        data = None

if not isinstance(data, dict) or "counts" not in data or "cases" not in data:
    reason = "timeout" if rc in (124, 137) else f"worker_crash_rc_{rc}"
    data = {
        "counts": {"total": 1, "pass": 0, "fail": 1},
        "families": {"execution": {"total": 1, "pass": 0, "fail": 1}},
        "cases": [
            {
                "id": "worker_execution",
                "family": "execution",
                "passed": False,
                "detail": {"rc": rc, "reason": reason, "log_tail": log_tail},
            }
        ],
        "all_passed": False,
        "abort_reason": reason,
    }
    reward = 0.0
else:
    data["worker_rc"] = rc
    if log_tail:
        data["worker_log_tail"] = log_tail
    all_ok = (
        rc == 0
        and bool(data.get("all_passed", False))
        and data["counts"].get("total", 0) > 0
        and data["counts"].get("fail", 1) == 0
    )
    reward = 1.0 if all_ok else 0.0

out_results.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
out_reward.write_text(f"{reward:.1f}\n", encoding="utf-8")
print(f"Verifier done: rc={rc}, reward={reward:.1f}, counts={data['counts']}")
PY

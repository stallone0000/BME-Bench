#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
rm -f /logs/verifier/results.json /logs/verifier/reward.txt

TMP_DIR="$(mktemp -d /tmp/bme169-verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

timeout -k 10 560 python3 /tests/verify.py >"$TMP_DIR/verify.stdout" 2>"$TMP_DIR/verify.stderr"
RC=$?
if [ -s "$TMP_DIR/verify.stderr" ]; then tail -c 4000 "$TMP_DIR/verify.stderr" >&2; fi

if [ ! -f /logs/verifier/results.json ] || [ ! -f /logs/verifier/reward.txt ]; then
    python3 - "$RC" "$TMP_DIR/verify.stderr" <<'PY'
import json, sys
rc = int(sys.argv[1])
try:
    with open(sys.argv[2], "r", encoding="utf-8", errors="replace") as f:
        stderr = f.read()[-4000:]
except Exception:
    stderr = ""
res = {
    "counts": {"total": 1, "pass": 0, "fail": 1},
    "reward": 0.0,
    "families": {"runner_guard": {"total": 1, "pass": 0, "fail": 1}},
    "cases": [{
        "family": "runner_guard",
        "id": "timeout_or_crash",
        "pass": False,
        "details": {"exit_code": rc, "stderr_tail": stderr},
    }],
}
with open("/logs/verifier/results.json", "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)
with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as f:
    f.write("0.0\n")
PY
fi

exit 0

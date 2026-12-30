#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_ERR="$(mktemp /tmp/bme229_driver_err.XXXXXX)"
cleanup() {
    rm -f "$TMP_ERR"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

timeout 590 python3 /tests/driver.py 2>"$TMP_ERR"
RC=$?

if [[ ! -f /logs/verifier/results.json || ! -f /logs/verifier/reward.txt ]]; then
    ERR_MSG="Driver exited with code ${RC} without writing verifier outputs"
    if [[ -s "$TMP_ERR" ]]; then
        ERR_MSG="${ERR_MSG}: $(head -c 500 "$TMP_ERR" | tr '\n' ' ')"
    fi
    python3 - "$ERR_MSG" <<'PY'
import json, sys
msg = sys.argv[1]
res = {
    "counts": {"total": 1, "pass": 0, "fail": 1},
    "reward": 0.0,
    "families": {"verifier_driver": {"total": 1, "pass": 0, "fail": 1, "passed": False}},
    "cases": [{"family": "verifier_driver", "name": "driver_execution", "passed": False, "detail": msg}],
}
with open("/logs/verifier/results.json", "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)
with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as f:
    f.write("0.0\n")
PY
fi

exit 0

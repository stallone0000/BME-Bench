#!/bin/bash
set -eu

TMP_WORKDIR=""
cleanup() {
    if [ -n "$TMP_WORKDIR" ] && [ -d "$TMP_WORKDIR" ]; then
        rm -rf "$TMP_WORKDIR"
    fi
}
trap cleanup EXIT

mkdir -p /logs/verifier
echo "0.0" > /logs/verifier/reward.txt
rm -f /logs/verifier/results.json

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

cd /tests
chmod 700 /tests 2>/dev/null || true

set +e
timeout 570 python3 -IB /tests/bench.py
RC=$?
set -e

if [ ! -s /logs/verifier/results.json ]; then
    REASON="verifier crashed with exit code ${RC}"
    if [ "$RC" -eq 124 ]; then
        REASON="verifier timed out after 570s"
    fi
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 72, "pass": 0, "fail": 72},
  "families": {
    "integrity_and_interface": {"pass": 0, "fail": 4, "total": 4}
  },
  "cases": [
    {
      "id": "verifier_execution",
      "family": "integrity_and_interface",
      "passed": false,
      "value": ${RC},
      "limit": 0,
      "detail": "${REASON}"
    }
  ],
  "summary": {"error": "${REASON}", "exit_code": ${RC}}
}
EOF
fi

if [ "$RC" -eq 0 ] && python3 -c 'import json; d=json.load(open("/logs/verifier/results.json")); raise SystemExit(0 if d["counts"]["total"] == 72 and d["counts"]["fail"] == 0 and d["counts"]["pass"] == 72 else 1)'; then
    echo "1.0" > /logs/verifier/reward.txt
else
    echo "0.0" > /logs/verifier/reward.txt
fi

exit 0

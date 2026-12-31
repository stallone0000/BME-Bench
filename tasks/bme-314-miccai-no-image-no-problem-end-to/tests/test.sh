#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/bme314-verify.XXXXXX)"
cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMP_WORK}"

rm -f /logs/verifier/results.json /logs/verifier/reward.txt

set +e
timeout -k 10 550 python3 /tests/verify_cine.py >"${TMP_WORK}/worker.log" 2>&1
RC=$?
set -e

if [[ ! -f /logs/verifier/results.json || ! -f /logs/verifier/reward.txt ]]; then
    TAIL_LOG="$(tail -c 2000 "${TMP_WORK}/worker.log" 2>/dev/null | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))')"
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"worker_execution": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [
    {
      "family": "worker_execution",
      "name": "worker_terminated_abnormally",
      "passed": false,
      "detail": {"exit_code": ${RC}, "log_tail": ${TAIL_LOG}}
    }
  ]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

if [[ -f "${TMP_WORK}/worker.log" ]]; then
    cat "${TMP_WORK}/worker.log"
fi

exit 0

#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

TMP_DIR="$(mktemp -d /tmp/bme216_verify.XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

RESULTS_PATH="/logs/verifier/results.json"
REWARD_PATH="/logs/verifier/reward.txt"
LOG_PATH="/logs/verifier/grader.log"

timeout --signal=TERM --kill-after=10 540 \
    python3 /tests/hidden_grader.py \
        --workspace /workspace \
        --out-results "${RESULTS_PATH}" \
        --out-reward "${REWARD_PATH}" \
        --tmp-dir "${TMP_DIR}" \
    > "${LOG_PATH}" 2>&1
RC=$?

if [[ ${RC} -ne 0 ]] || [[ ! -f "${REWARD_PATH}" ]] || [[ ! -f "${RESULTS_PATH}" ]]; then
    REASON="grader_exit_${RC}"
    if [[ ${RC} -eq 124 ]] || [[ ${RC} -eq 137 ]]; then
        REASON="timeout_exceeded_540s"
    fi
    python3 - "${RESULTS_PATH}" "${REWARD_PATH}" "${REASON}" "${LOG_PATH}" <<'PY'
import json, pathlib, sys
res_p, rew_p, reason, log_p = sys.argv[1:5]
tail = ""
if pathlib.Path(log_p).exists():
    tail = pathlib.Path(log_p).read_text(errors="replace")[-4000:]
payload = {
    "status": "fail",
    "reason": reason,
    "counts": {"total": 1, "pass": 0, "fail": 1},
    "families": {"runner": {"pass": 0, "fail": 1, "reason": reason}},
    "cases": [{"name": "runner_completion", "family": "runner", "passed": False, "detail": reason, "log_tail": tail}],
}
pathlib.Path(res_p).write_text(json.dumps(payload, indent=2) + "\n")
pathlib.Path(rew_p).write_text("0.0\n")
PY
fi

cat "${LOG_PATH}" || true
exit 0

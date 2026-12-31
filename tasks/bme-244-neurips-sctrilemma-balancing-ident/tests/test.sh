#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme_verifier.XXXXXX)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export OMP_WAIT_POLICY=PASSIVE
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMP_DIR}"

RESULTS_PATH="/logs/verifier/results.json"
REWARD_PATH="/logs/verifier/reward.txt"
rm -f "${RESULTS_PATH}" "${REWARD_PATH}"

timeout -k 10 560 python3 /tests/run_eval.py --out-dir /logs/verifier
STATUS=$?

if [[ ! -f "${RESULTS_PATH}" || ! -f "${REWARD_PATH}" ]]; then
    if [[ "${STATUS}" -eq 124 ]]; then
        REASON="Verifier process exceeded 560s wall-clock timeout"
    else
        REASON="Verifier process exited abnormally with status ${STATUS}"
    fi
    python3 - "${RESULTS_PATH}" "${REWARD_PATH}" "${STATUS}" "${REASON}" <<'PY'
import json, sys
res_path, rew_path, status, reason = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
payload = {
    "counts": {"total": 1, "pass": 0, "fail": 1},
    "families": {
        "F0_verifier_execution": {
            "pass": False,
            "total": 1,
            "passed": 0,
            "failed": 1,
            "error": reason,
            "exit_code": status,
        }
    },
    "cases": [
        {
            "id": "verifier_process",
            "family": "F0_verifier_execution",
            "pass": False,
            "detail": reason,
        }
    ],
    "reward": 0.0,
}
with open(res_path, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)
with open(rew_path, "w", encoding="utf-8") as f:
    f.write("0.0\n")
PY
fi

exit 0

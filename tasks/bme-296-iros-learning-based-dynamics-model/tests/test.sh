#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMPDIR_RUN="$(mktemp -d /tmp/bme296_verify.XXXXXX)"
cleanup() {
    rm -rf "${TMPDIR_RUN}"
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export TMPDIR="${TMPDIR_RUN}"

RESULTS_JSON="/logs/verifier/results.json"
REWARD_TXT="/logs/verifier/reward.txt"

rm -f "${RESULTS_JSON}" "${REWARD_TXT}"

timeout --kill-after=10 570 python3 /tests/run_verifier.py \
    --out "${RESULTS_JSON}" \
    --reward "${REWARD_TXT}"
RC=$?

if [[ ! -s "${RESULTS_JSON}" || ! -s "${REWARD_TXT}" ]]; then
    REASON="verifier_crashed_rc_${RC}"
    if [[ "${RC}" -eq 124 || "${RC}" -eq 137 ]]; then
        REASON="verifier_timeout_570s_rc_${RC}"
    fi
    cat > "${RESULTS_JSON}" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {
    "verifier_watchdog": {"total": 1, "pass": 0, "fail": 1, "passed": false}
  },
  "metrics": {},
  "cases": [
    {
      "id": "${REASON}",
      "family": "verifier_watchdog",
      "passed": false,
      "value": ${RC},
      "limit": 0,
      "detail": "Execution aborted or exceeded 570s watchdog"
    }
  ],
  "reward": 0.0
}
EOF
    echo "0.0" > "${REWARD_TXT}"
fi

exit 0

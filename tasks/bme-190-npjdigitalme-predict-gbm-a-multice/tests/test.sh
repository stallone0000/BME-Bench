#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

TMPDIR="$(mktemp -d)"
export TMPDIR
cleanup() {
    rm -rf "${TMPDIR}"
}
trap cleanup EXIT

RESULTS_FILE="/logs/verifier/results.json"
REWARD_FILE="/logs/verifier/reward.txt"
rm -f "${RESULTS_FILE}" "${REWARD_FILE}"

timeout -k 10 585 python3 /tests/run_verifier.py "${RESULTS_FILE}" "${REWARD_FILE}"
RC=$?

if [[ ! -s "${RESULTS_FILE}" ]] || [[ ! -s "${REWARD_FILE}" ]]; then
    cat > "${RESULTS_FILE}" <<EOF
{
  "reward": 0.0,
  "error": "verifier_subprocess_exit_${RC}",
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"fatal": {"passed": false, "exit_code": ${RC}}},
  "cases": [{"name": "verifier_timeout_or_crash", "family": "fatal", "passed": false, "details": {"exit_code": ${RC}}}]
}
EOF
    echo "0.0" > "${REWARD_FILE}"
fi

exit 0

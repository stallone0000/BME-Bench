#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMPDIR_VERIFIER="$(mktemp -d /tmp/verifier.XXXXXX)"

cleanup() {
    rm -rf "${TMPDIR_VERIFIER}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMPDIR_VERIFIER}"

RESULTS_JSON="/logs/verifier/results.json"
REWARD_TXT="/logs/verifier/reward.txt"

rm -f "${RESULTS_JSON}" "${REWARD_TXT}"

timeout -k 10 560 python3 /tests/verify.py "${RESULTS_JSON}" "${REWARD_TXT}"
RC=$?

if [[ ${RC} -ne 0 ]] || [[ ! -s "${RESULTS_JSON}" ]] || [[ ! -s "${REWARD_TXT}" ]]; then
    if [[ ${RC} -eq 124 ]] || [[ ${RC} -eq 137 ]]; then
        REASON="Verifier timed out or was killed (exit ${RC})"
    else
        REASON="Verifier process terminated unexpectedly (exit ${RC})"
    fi
    cat > "${RESULTS_JSON}" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "verifier_runtime", "family": "verifier_runtime", "passed": false, "detail": "${REASON}"}]
}
EOF
    printf "0.0\n" > "${REWARD_TXT}"
fi

exit 0

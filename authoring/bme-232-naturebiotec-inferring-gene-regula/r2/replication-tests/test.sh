#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMP_WORK="$(mktemp -d /tmp/verify_work.XXXXXX)"
cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=1
export TMPDIR="${TMP_WORK}"
export VERIFIER_RESULTS_PATH="/logs/verifier/results.json"
export VERIFIER_REWARD_PATH="/logs/verifier/reward.txt"
export VERIFIER_WORKSPACE="/workspace"

rm -f "${VERIFIER_RESULTS_PATH}" "${VERIFIER_REWARD_PATH}"

set +e
python3 /tests/verify_worker.py
EXIT_CODE=$?
set -e

if [ ! -f "${VERIFIER_RESULTS_PATH}" ] || [ ! -f "${VERIFIER_REWARD_PATH}" ]; then
    cat > "${VERIFIER_RESULTS_PATH}" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"F0_verifier_crash": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "F0_verifier_crash", "id": "worker_abnormal_exit", "pass": false, "details": {"exit_code": ${EXIT_CODE}}}]
}
EOF
    printf "0.0\n" > "${VERIFIER_REWARD_PATH}"
fi

exit 0

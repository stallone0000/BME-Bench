#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/verify-eeg-XXXXXX)"
cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMP_WORK}"

set +e
python3 /tests/run_verify.py
RC=$?
set -e

if [[ ! -f /logs/verifier/results.json || ! -f /logs/verifier/reward.txt ]]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"runtime_crash": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "runtime_crash", "name": "verifier_exit", "passed": false, "detail": "run_verify.py exited with code ${RC} without writing results"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0

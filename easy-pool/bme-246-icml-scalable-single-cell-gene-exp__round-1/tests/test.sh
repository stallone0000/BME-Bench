#!/usr/bin/env bash
set -u

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/bme246_verify.XXXXXX)"
cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

export TMPDIR="${TMP_WORK}"

python3 /tests/verify.py
rc=$?

if [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1, "passed": false}},
  "cases": [{"family": "verifier_runtime", "name": "verifier_exit", "passed": false, "detail": "verify.py exited with code ${rc} without writing output"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0

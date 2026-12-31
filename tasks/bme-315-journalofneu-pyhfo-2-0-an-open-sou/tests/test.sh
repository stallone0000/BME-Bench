#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

TMP_WORK=""
cleanup() {
    if [ -n "${TMP_WORK}" ] && [ -d "${TMP_WORK}" ]; then
        rm -rf "${TMP_WORK}"
    fi
}
trap cleanup EXIT

TMP_WORK="$(mktemp -d /tmp/bme_verifier.XXXXXX)"
export TMPDIR="${TMP_WORK}"

python3 /tests/evaluate.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"id": "verifier_crash", "family": "verifier_runtime", "passed": false, "detail": "evaluate.py exited ${rc} without writing outputs"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0

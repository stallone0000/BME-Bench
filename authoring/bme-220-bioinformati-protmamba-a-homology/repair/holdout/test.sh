#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/verifier_work.XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/verify.py
rc=$?

if [[ $rc -ne 0 ]] || [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1}},
  "suite": {},
  "cases": [{"name": "verifier_subprocess", "family": "verifier_crash", "passed": false, "detail": "verify.py exited with code ${rc}"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0

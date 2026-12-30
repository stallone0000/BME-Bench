#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
WORKDIR="$(mktemp -d /tmp/bme144_verify.XXXXXX)"
cleanup() {
    rm -rf "$WORKDIR"
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""

python3 /tests/verify.py --workdir "$WORKDIR" --out-dir /logs/verifier
status=$?

if [[ ! -f /logs/verifier/reward.txt || ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"grader_error": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "grader_error", "name": "verifier_execution", "pass": false, "detail": "verify.py exited with status ${status} without writing outputs"}]
}
EOF
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0

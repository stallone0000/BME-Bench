#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
TMPDIR_VERIFY="$(mktemp -d /tmp/bme255_verify.XXXXXX)"

cleanup() {
    rm -rf "${TMPDIR_VERIFY}" || true
}
trap cleanup EXIT

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export TMPDIR="${TMPDIR_VERIFY}"

python3 /tests/grader.py
RC=$?

if [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"grader_fatal": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "grader_fatal", "name": "grader_execution", "pass": false, "detail": "Grader exited with status ${RC} without writing results"}],
  "reward": 0.0
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0

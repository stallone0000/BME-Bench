#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMPDIR_WORK="$(mktemp -d /tmp/bme271_verifier.XXXXXX)"
cleanup() {
    rm -rf "${TMPDIR_WORK}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMPDIR_WORK}"

python3 /tests/grade.py --workspace /workspace --output-dir /logs/verifier
rc=$?

if [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    cat <<EOF > /logs/verifier/results.json
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"grader_wrapper": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "grader_wrapper", "name": "missing_output", "passed": false, "detail": "grade.py exited with rc=${rc} without writing outputs"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0

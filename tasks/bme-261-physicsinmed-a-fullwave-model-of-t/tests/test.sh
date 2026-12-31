#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_ROOT="$(mktemp -d /tmp/bme_grader_XXXXXX)"
cleanup() {
    rm -rf "${TMP_ROOT}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMP_ROOT}"

python3 /tests/verify.py
rc=$?

if [[ ${rc} -ne 0 ]] || [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"verifier_runtime": {"passed": false, "summary": "verifier exited with code ${rc}"}},
  "cases": [{"family": "verifier_runtime", "name": "verifier_completed", "passed": false, "detail": "exit code ${rc}"}]
}
EOF
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0

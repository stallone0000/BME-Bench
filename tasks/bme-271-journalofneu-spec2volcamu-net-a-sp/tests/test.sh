#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_WORK="$(mktemp -d /tmp/bmebench_testsh_XXXXXX)"
cleanup() {
    rm -rf "${TMP_WORK}" /tmp/bmebench_verify_* 2>/dev/null || true
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/grade.py
RC=$?

if [[ ! -f /logs/verifier/results.json || ! -f /logs/verifier/reward.txt ]]; then
    printf '{"reward": 0.0, "counts": {"total": 1, "pass": 0, "fail": 1}, "families": {"F0_runtime_error": {"total": 1, "pass": 0, "fail": 1}}, "cases": [{"family": "F0_runtime_error", "name": "grader_crash", "passed": false, "detail": "grade.py exited with code %d without writing outputs"}]}\n' "${RC}" > /logs/verifier/results.json
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0

#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_DIR=""
cleanup() {
    if [[ -n "${TMP_DIR}" && -d "${TMP_DIR}" ]]; then
        rm -rf "${TMP_DIR}"
    fi
}
trap cleanup EXIT

TMP_DIR="$(mktemp -d)"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

python3 /tests/grade.py 2>"${TMP_DIR}/grader.stderr"
RC=$?

if [[ -s "${TMP_DIR}/grader.stderr" ]]; then
    cat "${TMP_DIR}/grader.stderr" >&2
fi

if [[ ! -f /logs/verifier/reward.txt || ! -f /logs/verifier/results.json ]]; then
    cat <<EOF > /logs/verifier/results.json
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"grader_execution": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "grader_execution", "name": "grader_exit", "passed": false, "detail": "grader exited with rc=${RC} without writing outputs"}]
}
EOF
    printf '0.0\n' > /logs/verifier/reward.txt
fi

exit 0

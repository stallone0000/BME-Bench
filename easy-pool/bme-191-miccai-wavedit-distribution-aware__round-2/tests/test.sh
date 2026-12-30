#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/bme191-grader.XXXXXX)"

cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
export TMPDIR="${TMP_WORK}"

set +e
python3 /tests/run_grader.py
RC=$?
set -e

if [ "${RC}" -ne 0 ] || [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"submission_integrity_and_antibypass": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "submission_integrity_and_antibypass", "name": "grader_entrypoint", "pass": false, "detail": {"exit_code": ${RC}}}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0

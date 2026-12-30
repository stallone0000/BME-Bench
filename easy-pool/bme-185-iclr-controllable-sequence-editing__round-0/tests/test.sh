#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMPDIR_WORK="$(mktemp -d)"
cleanup() {
  rm -rf "${TMPDIR_WORK}"
}
trap cleanup EXIT

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${TMPDIR_WORK}"

rm -f /logs/verifier/results.json /logs/verifier/reward.txt

set +e
python3 /tests/verify_submission.py
RC=$?
set -e

if [ "${RC}" -ne 0 ] || [ ! -f /logs/verifier/results.json ] || [ ! -f /logs/verifier/reward.txt ]; then
  cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"execution": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"name": "verifier_execution", "family": "execution", "passed": false, "detail": "Verifier or candidate exited abnormally with code ${RC}"}]
}
EOF
  printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0

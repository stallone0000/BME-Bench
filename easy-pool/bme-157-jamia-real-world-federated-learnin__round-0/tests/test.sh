#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_WORK="$(mktemp -d /tmp/fedrad_grader.XXXXXX)"
cleanup() {
    rm -rf "${TMP_WORK}"
}
trap cleanup EXIT

export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/workspace
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TMPDIR="${TMP_WORK}"

python3 /tests/verify_all.py
RC=$?

if [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    echo "0.0" > /logs/verifier/reward.txt
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"F1_integrity_antibypass": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "F1_integrity_antibypass", "id": "verifier_crash", "passed": false, "details": {"exit_code": ${RC}}}],
  "reward": 0.0
}
EOF
fi

exit 0

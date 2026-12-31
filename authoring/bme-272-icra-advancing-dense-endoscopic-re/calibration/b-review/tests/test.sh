#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NVIDIA_VISIBLE_DEVICES=void
export PYTHONDONTWRITEBYTECODE=1

TMP_SCRATCH="$(mktemp -d /tmp/bme272_verifier_XXXXXX)"
chmod 755 "${TMP_SCRATCH}"
cleanup() {
    rm -rf "${TMP_SCRATCH}" /tmp/bme272_eval_* 2>/dev/null || true
}
trap cleanup EXIT

export TMPDIR="${TMP_SCRATCH}"

# Ensure /tests is not readable by unprivileged candidate worker (nobody)
chmod 700 /tests 2>/dev/null || true

set +e
timeout --signal=TERM --kill-after=15 550s python3 -B /tests/run_grader.py
RC=$?
set -e

if [[ ! -f /logs/verifier/reward.txt ]] || [[ ! -f /logs/verifier/results.json ]]; then
    cat > /logs/verifier/results.json <<EOF
{
  "task_id": "bme-272-icra-advancing-dense-endoscopic-re",
  "reward": 0.0,
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {"F00_harness": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "F00_harness", "id": "grader_exit", "passed": false, "detail": "Grader exited abnormally with rc=${RC}"}]
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0

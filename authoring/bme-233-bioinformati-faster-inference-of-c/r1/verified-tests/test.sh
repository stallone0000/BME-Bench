#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
printf "0.0\n" > /logs/verifier/reward.txt

export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2

SANDBOX="$(mktemp -d /tmp/bme233-verify.XXXXXX)"
cleanup() {
    rm -rf "${SANDBOX}"
}
trap cleanup EXIT

set +e
timeout --kill-after=15s 580s python3 -B /tests/grade.py \
    --workspace /workspace \
    --sandbox "${SANDBOX}" \
    --out-json /logs/verifier/results.json \
    --out-reward /logs/verifier/reward.txt
RC=$?
set -e

if [ "${RC}" -ne 0 ] || [ ! -s /logs/verifier/results.json ]; then
    printf "0.0\n" > /logs/verifier/reward.txt
    cat > /logs/verifier/results.json <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "reward": 0.0,
  "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"family": "verifier_runtime", "name": "grade_execution", "status": "fail", "details": {"exit_code": ${RC}}}]
}
EOF
fi

exit 0

#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1

TMP_GUARD=""
cleanup() {
    if [ -n "${TMP_GUARD}" ] && [ -e "${TMP_GUARD}" ]; then
        rm -rf "${TMP_GUARD}"
    fi
}
trap cleanup EXIT

TMP_GUARD="$(mktemp -d /tmp/bme289_eval_XXXXXX)"

python3 /tests/run_eval.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat <<EOF > /logs/verifier/results.json
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "passed": false,
  "families": {"verifier_crash": {"total": 1, "pass": 0, "fail": 1}},
  "cases": [{"name": "verifier_execution", "family": "verifier_crash", "passed": false, "detail": {"exit_code": ${rc}}}],
  "error": "verifier exited without writing results"
}
EOF
    printf "0.0\n" > /logs/verifier/reward.txt
fi

exit 0

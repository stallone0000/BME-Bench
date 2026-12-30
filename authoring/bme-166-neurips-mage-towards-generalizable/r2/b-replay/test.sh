#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMPDIR_VERIFIER="$(mktemp -d /tmp/eeg_verify.XXXXXX)"
cleanup() {
    rm -rf "${TMPDIR_VERIFIER}"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export TORCH_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1

OUT_JSON="/logs/verifier/results.json"
OUT_REWARD="/logs/verifier/reward.txt"

timeout -k 15 570 python3 -u /tests/run_verifier.py \
    --workspace /workspace \
    --out-json "${OUT_JSON}" \
    --out-reward "${OUT_REWARD}" \
    --workdir "${TMPDIR_VERIFIER}"
RC=$?

if [ ! -f "${OUT_JSON}" ] || [ ! -f "${OUT_REWARD}" ]; then
    cat > "${OUT_JSON}" <<EOF
{
  "counts": {"total": 1, "pass": 0, "fail": 1},
  "families": {
    "verifier_execution": {"total": 1, "pass": 0, "fail": 1, "passed": false}
  },
  "cases": [
    {
      "id": "verifier_runner",
      "family": "verifier_execution",
      "passed": false,
      "detail": "Verifier exited with status ${RC} without writing results (possible timeout or crash)"
    }
  ],
  "summary": {"exit_code": ${RC}}
}
EOF
    echo "0.0" > "${OUT_REWARD}"
fi

exit 0

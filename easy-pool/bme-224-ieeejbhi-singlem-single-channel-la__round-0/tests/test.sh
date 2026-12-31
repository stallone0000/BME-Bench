#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
WORK_TMP="$(mktemp -d /tmp/verify-XXXXXX)"

cleanup() {
    rm -rf "$WORK_TMP"
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"runtime":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"runtime","name":"grader_crash","passed":false,"details":{}}]}\n' > /logs/verifier/results.json
    fi
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python3 /tests/grade.py --workspace /workspace --tmp-dir "$WORK_TMP" --out-dir /logs/verifier || true
cat /logs/verifier/reward.txt

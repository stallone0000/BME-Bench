#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2

TMP_DIR="$(mktemp -d /tmp/bme262-verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

set +e
python3 /tests/run_verifier.py
RC=$?
set -e

if [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [ ! -f /logs/verifier/results.json ]; then
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"runtime":{"total":1,"pass":0,"fail":1,"passed":false}},"cases":[{"family":"runtime","name":"verifier_crash","passed":false,"exit_code":%d}],"passed":false}\n' "$RC" > /logs/verifier/results.json
fi

exit 0

#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

TMP_WORK_DIR="$(mktemp -d /tmp/bme287_verify_XXXXXX)"
cleanup() {
    rm -rf "$TMP_WORK_DIR"
}
trap cleanup EXIT

python3 /tests/grader.py --tmpdir "$TMP_WORK_DIR"
RC=$?

if [ ! -f /logs/verifier/reward.txt ]; then
    echo "0.0" > /logs/verifier/reward.txt
fi
if [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"grader_crash":{"total":1,"pass":0,"fail":1,"passed":false}},"cases":[{"family":"grader_crash","name":"unexpected_exit","passed":false,"detail":"grader.py exited with rc=$RC"}]}
EOF
fi
exit 0

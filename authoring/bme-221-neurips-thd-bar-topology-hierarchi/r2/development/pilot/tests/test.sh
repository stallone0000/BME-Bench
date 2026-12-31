#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier
TMP_WORK=$(mktemp -d /tmp/verify.XXXXXX)

cleanup() {
    rm -rf "$TMP_WORK"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$TMP_WORK"

python3 /tests/run_verifier.py
rc=$?

if [ ! -f /logs/verifier/reward.txt ]; then
    printf "0.0\n" > /logs/verifier/reward.txt
fi
if [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"fatal":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"fatal","name":"test_runner_crash","passed":false,"detail":"run_verifier.py exited with code ${rc}"}]}
EOF
fi
exit 0

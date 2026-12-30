#!/usr/bin/env bash
set -u

mkdir -p /logs/verifier

TMP_DIR="$(mktemp -d /tmp/bme146-verify.XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

python3 -I /tests/grade.py
RC=$?

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    cat > /logs/verifier/results.json <<EOF
{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"fatal_error":"grader_exited_${RC}","families":{"runtime":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"runtime","id":"grader_execution","pass":false,"details":{"exit_code":${RC}}}]}
EOF
    echo "0.0" > /logs/verifier/reward.txt
fi

exit 0

#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMP_WORK="$(mktemp -d /tmp/bme_verify.XXXXXX)"

cleanup() {
    rm -rf "${TMP_WORK}"
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"runtime":{"total":1,"pass":0,"fail":1,"passed":false}},"cases":[{"family":"runtime","name":"grader_execution","passed":false,"details":{"error":"grader did not produce results.json"}}]}\n' > /logs/verifier/results.json
    fi
}
trap cleanup EXIT

export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="/workspace:/tests"
export TMPDIR="${TMP_WORK}"

rm -f /logs/verifier/reward.txt /logs/verifier/results.json

timeout -k 10 585 python3 -I -c "import sys; sys.path[:0]=['/tests','/workspace']; import b_grader; raise SystemExit(b_grader.main())"
RC=$?

if [ "${RC}" -ne 0 ] && [ ! -f /logs/verifier/reward.txt ]; then
    printf '0.0\n' > /logs/verifier/reward.txt
    printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"runtime":{"total":1,"pass":0,"fail":1,"passed":false}},"cases":[{"family":"runtime","name":"grader_timeout_or_crash","passed":false,"details":{"exit_code":%d}}]}\n' "${RC}" > /logs/verifier/results.json
fi

exit 0

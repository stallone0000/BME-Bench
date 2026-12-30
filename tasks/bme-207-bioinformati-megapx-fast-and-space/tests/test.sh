#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

cleanup() {
    if [ ! -f /logs/verifier/reward.txt ]; then
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
    if [ ! -f /logs/verifier/results.json ]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"verifier_runtime":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"verifier_runtime","name":"grader_crash","passed":false,"detail":"grader exited without writing results.json"}]}\n' > /logs/verifier/results.json
    fi
}
trap cleanup EXIT

python3 /tests/grade.py
rc=$?
if [ "$rc" -ne 0 ]; then
    printf '0.0\n' > /logs/verifier/reward.txt
fi
exit 0

#!/usr/bin/env bash
set -euo pipefail

mkdir -p /logs/verifier

cleanup() {
    rm -rf /tmp/bmebench_b136_* 2>/dev/null || true
}
trap cleanup EXIT

set +e
python3 /tests/verify.py
rc=$?
set -e

if [ ! -f /logs/verifier/reward.txt ] || [ ! -f /logs/verifier/results.json ]; then
    echo "0.0" > /logs/verifier/reward.txt
    printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"verifier_crash":{"pass":0,"fail":1,"status":"fail"}},"cases":[{"family":"verifier_crash","name":"unexpected_exit","pass":false,"detail":{"exit_code":%d}}]}\n' "$rc" > /logs/verifier/results.json
fi

exit 0

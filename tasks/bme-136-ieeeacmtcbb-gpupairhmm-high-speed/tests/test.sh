#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cleanup() {
    if [[ ! -f /logs/verifier/reward.txt ]]; then
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
    if [[ ! -f /logs/verifier/results.json ]]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"reward":0.0,"families":{"harness":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"harness","name":"unexpected_exit","passed":false,"detail":"verifier exited before writing results"}]}\n' > /logs/verifier/results.json
    fi
}
trap cleanup EXIT

python3 "${SCRIPT_DIR}/verify_suite.py"
rc=$?
if [[ $rc -ne 0 ]]; then
    printf '0.0\n' > /logs/verifier/reward.txt
fi
exit 0

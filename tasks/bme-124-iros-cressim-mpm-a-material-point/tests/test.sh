#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier

TMP_MARKER=""
cleanup() {
    if [[ -n "${TMP_MARKER}" && -e "${TMP_MARKER}" ]]; then
        rm -rf "${TMP_MARKER}" || true
    fi
}
trap cleanup EXIT

timeout 580s python3 /tests/verify.py
rc=$?
if [[ $rc -ne 0 ]]; then
    if [[ ! -f /logs/verifier/reward.txt ]]; then
        printf '0.0\n' > /logs/verifier/reward.txt
    fi
    if [[ ! -f /logs/verifier/results.json ]]; then
        printf '{"counts":{"total":1,"pass":0,"fail":1},"families":{"timeout":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"timeout","name":"outer_timeout","passed":false,"detail":"grader exited with code %d"}]}\n' "$rc" > /logs/verifier/results.json
    fi
fi
exit 0

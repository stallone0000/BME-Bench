#!/usr/bin/env bash
set -uo pipefail

mkdir -p /logs/verifier
TMPDIR_WORK="$(mktemp -d /tmp/bme_verifier.XXXXXX)"
cleanup() {
    rm -rf "$TMPDIR_WORK"
}
trap cleanup EXIT

if ! python3 /tests/grade_driver.py "$TMPDIR_WORK"; then
    if [ ! -f /logs/verifier/results.json ]; then
        cat > /logs/verifier/results.json <<'JSON'
{"counts":{"total":1,"pass":0,"fail":1},"families":{"verifier_crash":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"verifier_crash","name":"driver_exit","passed":false,"detail":"grade_driver exited abnormally"}]}
JSON
    fi
    if [ ! -f /logs/verifier/reward.txt ]; then
        echo "0.0" > /logs/verifier/reward.txt
    fi
fi
exit 0

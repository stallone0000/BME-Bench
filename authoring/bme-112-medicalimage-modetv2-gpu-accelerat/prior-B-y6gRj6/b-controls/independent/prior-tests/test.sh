#!/bin/bash
set -eu
mkdir -p /logs/verifier
fallback() {
    echo 0.0 > /logs/verifier/reward.txt
    echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"execution","name":"timeout_or_crash","passed":false}]}' > /logs/verifier/results.json
}
fallback
tmp=$(mktemp -d /tmp/registration.XXXXXXXX)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
cd "$tmp"
timeout -k 5s 575s python3 -I -B /tests/grade.py || fallback

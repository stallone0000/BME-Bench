#!/bin/bash
set -eu
mkdir -p /logs/verifier
chmod 700 /logs/verifier /tests
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"startup":{"total":1,"pass":0,"fail":1}},"cases":[{"family":"startup","ok":false}]}' >/logs/verifier/results.json
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
python3 -IB /tests/grade.py "$tmp" || exit 0

#!/bin/bash
set -eu
mkdir -p /logs/verifier
tmp=$(mktemp -d)
cleanup() { rm -rf "$tmp"; }
trap cleanup EXIT
cd /workspace
echo 0.0 > /logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"execution","pass":false}]}' > /logs/verifier/results.json
python3 -IB /tests/check.py "$tmp" || exit 0

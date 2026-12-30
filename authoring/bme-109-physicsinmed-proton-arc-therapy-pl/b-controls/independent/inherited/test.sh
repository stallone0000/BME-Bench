#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 >reward.txt
echo '{"counts":{"total":12,"pass":0,"fail":12},"families":{},"cases":[],"error":"verifier interrupted"}' >results.json
temp=$(mktemp -d)
cleanup() { rm -rf -- "$temp"; }
trap cleanup EXIT
python3 -IB /tests/check.py "$temp"

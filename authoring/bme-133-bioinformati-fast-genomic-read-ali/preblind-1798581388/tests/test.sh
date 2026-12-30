#!/bin/bash
set -eu
export PATH=/usr/bin:/bin
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 > reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"setup":false},"cases":[{"name":"setup","pass":false}]}' > results.json
temp=$(mktemp -d)
cleanup() { rm -rf -- "$temp"; }
trap cleanup EXIT
cd "$temp"
ulimit -c 0
ulimit -v 1048576
python3 -IB /tests/verify.py

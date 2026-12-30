#!/bin/sh
set -eu
export PATH=/usr/bin:/bin
unset PYTHONPATH LD_PRELOAD LD_LIBRARY_PATH
mkdir -p /logs/verifier
cd /logs/verifier
printf '0.0\n' > reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"infrastructure":false},"cases":[{"name":"verifier","pass":false}]}' > results.json
work=$(mktemp -d)
cleanup() { rm -rf "$work"; }
trap cleanup EXIT
chmod 700 /tests
timeout -k 2 580 python3 -I /tests/grade.py "$work" || exit 0

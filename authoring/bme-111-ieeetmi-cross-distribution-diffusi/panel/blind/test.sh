#!/bin/bash
set -eu
umask 077
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 > reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"runtime":false},"cases":[{"name":"startup or runtime failure","pass":false}]}' >results.json
work=$(mktemp -d)
cleanup() { rm -rf -- "$work"; }
trap cleanup EXIT
chmod 700 /tests /logs/verifier
chmod 755 "$work"
python3 -IB /tests/monitor.py "$work" || exit 0
echo 1.0 > reward.txt

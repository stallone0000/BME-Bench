#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 >reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"startup":false},"cases":[{"name":"startup","pass":false}]}' >results.json
work=$(mktemp -d)
cleanup() { rm -rf -- "$work"; }
trap cleanup EXIT
chmod 711 "$work"
cd "$work"
ulimit -c 0
exec_python=/usr/bin/python3
"$exec_python" -IB /tests/verify.py || true

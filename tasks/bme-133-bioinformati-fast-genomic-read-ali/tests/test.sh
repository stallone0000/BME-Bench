#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"setup":false},"cases":[{"name":"setup","pass":false}]}' >/logs/verifier/results.json
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
cd "$tmp"
exec_path=/usr/local/bin:/usr/bin:/bin
env -i PATH="$exec_path" LC_ALL=C python3 -B /tests/verify.py || echo 'Verification failed'

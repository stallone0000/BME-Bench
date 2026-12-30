#!/bin/sh
set -eu
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"startup":{"fail":1}},"cases":[{"name":"startup","pass":false}]}' >/logs/verifier/results.json
tmp=$(mktemp -d)
cleanup(){ rm -rf -- "$tmp"; }
trap cleanup EXIT
chmod 700 /tests /logs/verifier
cd /tests
/usr/bin/python3 -I grade.py "$tmp" || echo 'Verifier failed closed'

#!/bin/bash
set -eu
mkdir -p /logs/verifier
chmod 700 /tests /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"runtime":{"total":1,"pass":0,"fail":1}},"cases":[{"name":"runtime","passed":false}]}' >/logs/verifier/results.json
tmp=$(mktemp -d)
cleanup() { rm -rf -- "$tmp"; }
trap cleanup EXIT
chmod 711 "$tmp"
cd "$tmp"
timeout -k 2 593 python3 -IB /tests/grade.py "$tmp" || echo 0.0 >/logs/verifier/reward.txt

#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":12,"pass":0,"fail":12},"families":{},"cases":[],"errors":["startup"]}' >/logs/verifier/results.json
work=$(mktemp -d)
cleanup() { rm -rf -- "$work"; }
trap cleanup EXIT
chmod 711 "$work"
chmod 700 /tests /logs/verifier /workspace
cd /
python3 -IB /tests/watch.py "$work" || true

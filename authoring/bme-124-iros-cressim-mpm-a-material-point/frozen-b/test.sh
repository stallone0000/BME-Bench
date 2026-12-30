#!/bin/bash
set -eu
export PATH=/usr/bin:/bin
cd /tests
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":13,"pass":0,"fail":13},"families":{},"cases":[],"error":"interrupted"}' >/logs/verifier/results.json
tmp=$(mktemp -d)
cleanup(){ rm -rf "$tmp"; }
trap cleanup EXIT
python3 -I grade.py "$tmp"

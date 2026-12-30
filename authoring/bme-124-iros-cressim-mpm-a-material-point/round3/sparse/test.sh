#!/bin/sh
set -eu
export PATH=/usr/bin:/bin
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"execution","pass":false}]}' >/logs/verifier/results.json
tmp=$(mktemp -d)
cleanup(){ rm -rf "$tmp"; }
trap cleanup EXIT
timeout -k 3 590 python3 -I /tests/grade.py "$tmp" || exit 0

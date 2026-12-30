#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"execution":false},"cases":[{"name":"execution","pass":false}]}' >/logs/verifier/results.json
d=$(mktemp -d)
cleanup(){ rm -rf -- "$d"; }
trap cleanup EXIT
cd "$d"
chmod 711 .
python3 -IB /tests/grade.py

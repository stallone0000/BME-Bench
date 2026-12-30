#!/bin/bash
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
echo 0.0 > reward.txt
echo '{"counts":{"total":1,"pass":0,"fail":1},"families":{"infra":{"fail":1}},"cases":[{"name":"incomplete","pass":false}]}' > results.json
tmp=$(mktemp -d)
cleanup(){ rm -rf "$tmp"; }
trap cleanup EXIT
chmod 700 "$tmp"
cp -r /tests/. "$tmp/"
cd "$tmp"
timeout -k 3 580 /usr/bin/python3 -IB grade.py || true

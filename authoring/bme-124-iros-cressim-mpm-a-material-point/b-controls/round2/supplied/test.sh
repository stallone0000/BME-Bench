#!/bin/sh
set -eu
mkdir -p /logs/verifier
cd /logs/verifier
printf '0.0\n' >reward.txt
printf '%s\n' '{"counts":{"total":1,"pass":0,"fail":1},"families":{"infrastructure":{"pass":0,"fail":1,"total":1}},"cases":[{"name":"interrupted","pass":false}]}' >results.json
scratch=$(mktemp -d /tmp/verify.XXXXXXXX)
cleanup(){ rm -rf -- "$scratch"; }
trap cleanup EXIT
timeout -k 2 580 /usr/bin/python3 -IB /tests/grade.py "$scratch" || exit 0

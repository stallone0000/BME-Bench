#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
timeout -k 5 580 python3 -IB /tests/verify.py || exit 0

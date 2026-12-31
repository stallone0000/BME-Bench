#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
if timeout -k 5 560 python3 -IB /tests/verify.py; then
    echo 1.0 > /logs/verifier/reward.txt
fi
cat /logs/verifier/reward.txt

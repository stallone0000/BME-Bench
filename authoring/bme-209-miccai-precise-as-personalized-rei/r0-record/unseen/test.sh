#!/bin/bash
set -eu
mkdir -p /logs/verifier
printf '0.0\n' > /logs/verifier/reward.txt
cd "$(dirname "$0")"
if python3 -IB verify.py; then
    printf '1.0\n' > /logs/verifier/reward.txt
fi

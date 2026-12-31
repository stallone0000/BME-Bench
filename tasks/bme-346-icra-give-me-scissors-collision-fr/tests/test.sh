#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
if python3 -IB "$(dirname "$(realpath "$0")")/verify.py"; then
    echo 1.0 > /logs/verifier/reward.txt
fi

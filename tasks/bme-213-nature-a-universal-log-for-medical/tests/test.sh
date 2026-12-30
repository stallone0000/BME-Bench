#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
if python3 -I -B /tests/check.py; then
    echo 1.0 >/logs/verifier/reward.txt
fi

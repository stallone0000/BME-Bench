#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
cd /workspace
if python3 -IB /tests/grade.py; then
    echo 1.0 > /logs/verifier/reward.txt
fi

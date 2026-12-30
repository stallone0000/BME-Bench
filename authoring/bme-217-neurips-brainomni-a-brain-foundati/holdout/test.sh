#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 >/logs/verifier/reward.txt
cd /tests
if python3 -IB grade.py; then
    echo 1.0 >/logs/verifier/reward.txt
fi

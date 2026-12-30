#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
cd /tests
if /usr/bin/python3 -I -B verify.py; then
    echo 1.0 > /logs/verifier/reward.txt
fi

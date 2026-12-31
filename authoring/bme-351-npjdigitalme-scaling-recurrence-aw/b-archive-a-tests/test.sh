#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
if python3 -I -c 'import sys; sys.path.insert(0,"/tests"); import grade; sys.exit(0 if grade.evaluate(317091) else 1)'; then
    echo 1.0 > /logs/verifier/reward.txt
fi

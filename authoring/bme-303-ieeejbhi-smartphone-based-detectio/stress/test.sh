#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
if (cd /opt/reference && sha256sum --status -c /tests/fixed.sha256) && python3 -IB /tests/grade.py; then
    echo 1.0 > /logs/verifier/reward.txt
fi

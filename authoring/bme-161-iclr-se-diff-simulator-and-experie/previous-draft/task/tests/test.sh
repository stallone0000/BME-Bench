#!/usr/bin/env bash
set -euo pipefail

mkdir -p /logs/verifier

if python3 /tests/grade_hidden.py --workspace /workspace --tests-dir /tests --suite dev --json-out /logs/verifier/verifier_report.json; then
    echo "1" > /logs/verifier/reward.txt
else
    echo "0" > /logs/verifier/reward.txt
fi

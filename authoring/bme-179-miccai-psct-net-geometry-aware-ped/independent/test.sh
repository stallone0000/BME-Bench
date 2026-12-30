#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
cd /workspace
sha256sum --check --status /opt/scanner.sha256
python3 -I -B -u /tests/evaluate.py
echo 1.0 > /logs/verifier/reward.txt

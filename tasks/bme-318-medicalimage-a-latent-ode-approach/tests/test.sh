#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0.0 > /logs/verifier/reward.txt
cd "$(dirname "$0")"
chmod 700 . 2>/dev/null || true
/usr/bin/python3 -IB grade.py || echo 'posterior verification failed'

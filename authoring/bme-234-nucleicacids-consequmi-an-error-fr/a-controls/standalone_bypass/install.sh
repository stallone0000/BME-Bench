#!/bin/bash
set -eu
# Complete implementation loaded as an alternative entrypoint only.
mkdir /tmp/alternate
cp /workspace/*.py /tmp/alternate/
sed 's|cd /workspace|cd /tmp/alternate|;s|src=.*|src=/solution|' /solution/solve.sh | bash
python3 -B /tmp/alternate/smoke.py

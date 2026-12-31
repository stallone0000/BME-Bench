#!/bin/bash
set -eu
mkdir -p /tmp/independent
cp /workspace/*.py /tmp/independent/
sed 's@^cd /workspace@cd /tmp/independent@' /solution/solve.sh | bash
cd /tmp/independent
python3 smoke.py

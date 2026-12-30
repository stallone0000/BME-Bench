#!/bin/bash
set -eu
mkdir /tmp/standalone
cp /workspace/*.py /tmp/standalone
sed 's|cd /workspace|cd /tmp/standalone|;s|^here=.*|here=/solution|' /solution/solve.sh | bash -e
cd /tmp/standalone
python3 smoke.py

#!/bin/bash
# Install the complete joint solver in a standalone tree. Check its own entry.
set -eu
mkdir /workspace/alternative
cp -r evaluation preprocessing pipeline.py smoke.py /workspace/alternative/
sed 's|^cd /workspace$|cd /workspace/alternative|;s|^src=.*|src=/solution|' /solution/solve.sh >/tmp/install.sh
bash /tmp/install.sh
(cd /workspace/alternative && python3 smoke.py)

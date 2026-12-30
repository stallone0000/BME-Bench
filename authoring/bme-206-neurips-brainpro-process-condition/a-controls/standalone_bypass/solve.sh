#!/bin/sh
set -eu
cp /solution/offline.py /workspace/
python3 /workspace/offline.py
cd /workspace
sed -i '/^    # Extension point/,$d' spatial.py
cat /solution/wrapper.inc >> spatial.py
python3 smoke.py

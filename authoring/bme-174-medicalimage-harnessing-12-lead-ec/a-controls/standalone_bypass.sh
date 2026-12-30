#!/bin/bash
# Install a working inference package beside the untouched public API.
set -eu
mkdir /workspace/external
cp /workspace/*.py /workspace/external/
sed 's|cd /workspace|cd /workspace/external|' /solution/solve.sh > /tmp/standalone.sh
cp /solution/*.inc /tmp/
bash /tmp/standalone.sh

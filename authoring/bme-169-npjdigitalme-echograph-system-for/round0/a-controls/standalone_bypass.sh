#!/bin/bash
set -eu
# Install the entire working solution as a separate package, with its own entry.
mkdir /workspace/standalone
cp /workspace/*.py /workspace/standalone/
cd /workspace/standalone
sed 's|cd /workspace|cd /workspace/standalone|;s|here=.*|here=/solution|' /solution/solve.sh | bash
python3 -c "from relation import RelationExtractor; from decoder import compress; from rewards import audit"

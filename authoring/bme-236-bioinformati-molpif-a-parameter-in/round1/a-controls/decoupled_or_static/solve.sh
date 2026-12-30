#!/bin/bash
set -eu
bash /solution/solve.sh
cd /workspace/core/models
# Preserve exact audits and support. Optimize terminal geometry, contacts
# and bond topology as a structural coreset, leaving types to the audit.
sed -i 's/48\.\//0.\//;s/64\*30\./64*0./' reduce.py

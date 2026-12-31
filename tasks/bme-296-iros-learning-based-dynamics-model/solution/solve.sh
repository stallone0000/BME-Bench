#!/bin/bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
cd /workspace/models
sed -i '/^# EDIT BELOW/,$d' dynamics.py policy.py
printf '# EDIT BELOW\n' >> dynamics.py
printf '# EDIT BELOW\n' >> policy.py
cat "$here/transmission.py" >> dynamics.py
cat "$here/planner.py" >> policy.py

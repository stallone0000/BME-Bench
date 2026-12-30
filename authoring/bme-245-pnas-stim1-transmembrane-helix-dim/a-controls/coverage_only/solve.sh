#!/bin/bash
set -eu
/solution/solve.sh
cd /workspace
sed -i '/^# === EXTENSION ===$/q' core/selector.py
cat "$(dirname "$0")/selector.py" >>core/selector.py

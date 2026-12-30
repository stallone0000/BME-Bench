#!/bin/bash
set -eu
mkdir -p /workspace/independent
cp /workspace/*.py /workspace/independent
cd /workspace/independent
for file in preprocessing postprocessing; do
    sed -i '/^# EDIT BELOW/,$ { /^# EDIT BELOW/!d; }' "$file.py"
    cat "/solution/$file.py" >> "$file.py"
done
python3 smoke.py

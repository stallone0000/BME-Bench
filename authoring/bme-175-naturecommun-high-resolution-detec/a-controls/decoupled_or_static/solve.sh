#!/bin/bash
set -eu
cd /workspace
for file in preprocessing postprocessing; do
    sed -i '/^# EDIT BELOW/,$ { /^# EDIT BELOW/!d; }' "$file.py"
    cat "$(dirname "$0")/$file.py" >> "$file.py"
done

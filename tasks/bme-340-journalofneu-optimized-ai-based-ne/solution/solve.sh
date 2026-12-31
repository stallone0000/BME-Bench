#!/bin/bash
set -eu
here=$(dirname "$(realpath "$0")")
cd /workspace
for pair in prepare_nsddata:vascular regression_nn:inverse; do
    file=${pair%:*}.py
    sed -i '/^# Estimation extension/,$ { /^# Estimation extension/!d; }' "$file"
    cat "$here/${pair#*:}.py" >> "$file"
done

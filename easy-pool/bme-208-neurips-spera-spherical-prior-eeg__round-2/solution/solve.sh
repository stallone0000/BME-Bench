#!/bin/bash
set -eu
cd /workspace/eeg
d=$(dirname "$(realpath "$0")")
for pair in spatial:field encoder:recover; do
    file=${pair%:*}.py
    sed -i '/# BEGIN EXTENSION/q' "$file"
    cat "$d/${pair#*:}.inc" >> "$file"
done
cp "$d/inference.py" .

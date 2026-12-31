#!/bin/bash
set -eu
cd /workspace
for file in recipes/features outputs/filters; do
    sed -i '/^# Extension point$/q' "$file.py"
    cat "/solution/${file##*/}.py" >> "$file.py"
done

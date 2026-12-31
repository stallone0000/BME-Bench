#!/bin/bash
set -eu
cd /workspace
for pair in steering:inverse selectivity:fiber; do
    file=${pair%:*}.py
    sed -i '/^def \(calibrate\|excitability\)(/,$d' "$file"
    cat "$(dirname "$0")/${pair#*:}.py" >> "$file"
done

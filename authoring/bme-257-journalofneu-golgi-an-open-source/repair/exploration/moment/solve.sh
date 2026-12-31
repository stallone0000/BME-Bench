#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd /workspace
for pair in steering:inverse selectivity:fiber; do
    file=${pair%:*}.py
    sed -i '/^def \(calibrate\|excitability\)(/,$d' "$file"
    cat "$here/${pair#*:}.py" >> "$file"
done

#!/bin/bash
set -eu
cd /workspace
dir=$(dirname "$(realpath "$0")")
for pair in tabular:evidence unify:fusion; do
    file="drift/${pair%:*}.py"
    sed -i '/^# --- extension ---$/q' "$file"
    cat "$dir/${pair#*:}" >> "$file"
done

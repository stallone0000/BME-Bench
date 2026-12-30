#!/bin/sh
set -eu
cd /workspace
dir=$(dirname "$(realpath "$0")")
for spec in trajectory:profiles cluster:reduce; do
    file=${spec%:*}.py
    sed -i '/# EDIT BELOW/q' "$file"
    cat "$dir/${spec#*:}.inc" >> "$file"
done

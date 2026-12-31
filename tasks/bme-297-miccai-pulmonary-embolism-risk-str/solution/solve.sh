#!/bin/bash
set -eu
cd /workspace
src="$(dirname "$(realpath "$0")")"
cp "$src/shadow.py" .
for module in vn_g scores; do
    sed -i '/^# EXTEND BELOW/,$ { /^# EXTEND BELOW/!d; }' "$module.py"
    cat "$src/$module.inc" >> "$module.py"
done

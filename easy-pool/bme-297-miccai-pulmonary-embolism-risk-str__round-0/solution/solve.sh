#!/bin/bash
set -eu
cd /workspace
src="$(dirname "$(realpath "$0")")"
for module in vn_g scores; do
    sed -i '/^# EXTEND BELOW/,$ { /^# EXTEND BELOW/!d; }' "$module.py"
    cat "$src/$module.inc" >> "$module.py"
done

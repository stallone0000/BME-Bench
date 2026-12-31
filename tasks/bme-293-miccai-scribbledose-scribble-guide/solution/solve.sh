#!/bin/sh
set -eu
cd /workspace
for module in prototype guidance; do
    sed -i '/^# Editable extension/q' "$module.py"
    cat "$(dirname "$0")/$module.inc" >> "$module.py"
done

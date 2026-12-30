#!/bin/bash
set -eu
cd /workspace
for name in observer controller; do
    sed -i '/^    # BEGIN implementation$/q' "$name.py"
    cat "$(dirname "$0")/$name.inc" >> "$name.py"
done

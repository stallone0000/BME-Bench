#!/bin/bash
set -eu
cd /workspace
here=$(dirname "$(realpath "$0")")
for file in instrument stripes; do
    sed -i '/^    # EXTENSION/,$ { /^    # EXTENSION/!d; }' "$file.py"
    cat "$here/$file.inc" >> "$file.py"
done
cp "$here/inverse.py" .

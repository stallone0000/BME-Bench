#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cd /workspace
for name in observer controller; do
    sed -i '/^    # BEGIN implementation$/q' "$name.py"
    cat "$here/$name.inc" >> "$name.py"
done

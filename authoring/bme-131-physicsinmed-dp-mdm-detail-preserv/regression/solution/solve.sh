#!/bin/sh
set -eu
cd /workspace
for name in sampling SAKE; do
    sed -i '/^# Editable implementation below$/q' "$name.py"
    cat "/solution/$name.inc" >> "$name.py"
done

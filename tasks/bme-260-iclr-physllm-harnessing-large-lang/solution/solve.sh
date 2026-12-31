#!/bin/bash
set -eu
cd /workspace
for f in series post_process; do
    sed -i '/# EDIT BELOW/,$ { /# EDIT BELOW/!d; }' "$f.py"
    cat "/solution/$f.inc" >> "$f.py"
done

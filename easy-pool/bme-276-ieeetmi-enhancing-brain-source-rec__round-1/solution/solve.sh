#!/bin/bash
set -eu
cd /workspace
for f in EEG_forward_model unet; do
    sed -i '/# EDIT BELOW/q' "$f.py"
    cat "/solution/$f.inc" >> "$f.py"
done
